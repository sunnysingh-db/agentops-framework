import mlflow
from databricks_langchain import (
    ChatDatabricks,
    UCFunctionToolkit,
    CheckpointSaver,
)
from typing import Any, Generator
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from langchain.agents import create_agent
# from langchain.agents.middleware import (
#     dynamic_prompt,
#     ModelRequest,
#     ModelFallbackMiddleware,
#     ModelRetryMiddleware,
#     ToolRetryMiddleware,
# )
from typing import Any, Generator, Literal, Optional
import json
import uuid
from langchain_core.messages import AIMessageChunk

class LangGraphResponsesAgent(ResponsesAgent):
    def __init__(self,llm,middleware,tools,lakebase_instance):
        # self.agent = agent
        self.llm = llm
        self.middleware = middleware
        self.tools = tools
        self.lakebase_instance = lakebase_instance

    def _responses_to_cc(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        """Converts Responses API output to ChatCompletion messages."""
        msg_type = message.get("type")
        if msg_type == "function_call":
            return [
                {
                    "role": "assistant",
                    "content": "tool call",
                    "tool_calls": [
                        {
                            "id": message["call_id"],
                            "type": "function",
                            "function": {
                                "arguments": message["arguments"],
                                "name": message["name"],
                            },
                        }
                    ],
                }
            ]
        elif msg_type == "message" and isinstance(message["content"], list):
            return [
                {"role": message["role"], "content": content["text"]}
                for content in message["content"]
            ]
        elif msg_type == "reasoning":
            return [{"role": "assistant", "content": json.dumps(message["summary"])}]
        elif msg_type == "function_call_output":
            return [
                {
                    "role": "tool",
                    "content": message["output"],
                    "tool_call_id": message["call_id"],
                }
            ]
        compatible_keys = ["role", "content", "name", "tool_calls", "tool_call_id"]
        filtered = {k: v for k, v in message.items() if k in compatible_keys}
        return [filtered] if filtered else []

    def _prep_msgs_for_cc_llm(self, responses_input) -> list[dict[str, Any]]:
        """Converts Responses input to ChatCompletion dicts."""
        cc_msgs = []
        for msg in responses_input:
            cc_msgs.extend(self._responses_to_cc(msg.model_dump()))

    def _langchain_to_responses(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Converts ChatCompletion dicts to Responses output items."""
        for message in messages:
            message = message.model_dump()
            role = message["type"]
            if role == "ai":
                if tool_calls := message.get("tool_calls"):
                    return [
                        self.create_function_call_item(
                            id=message.get("id") or str(uuid.uuid4()),
                            call_id=tool_call["id"],
                            name=tool_call["name"],
                            arguments=json.dumps(tool_call["args"]),
                        )
                        for tool_call in tool_calls
                    ]
                else:
                    return [
                        self.create_text_output_item(
                            text=message["content"],
                            id=message.get("id") or str(uuid.uuid4()),
                        )
                    ]
            elif role == "tool":
                return [
                    self.create_function_call_output_item(
                        call_id=message["tool_call_id"],
                        output=message["content"],
                    )
                ]
            elif role == "user":
                return [message]

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """Batch prediction for MLflow interface."""

        outputs = [
            event.item
            for event in self.predict_stream(request)
            if event.type == "response.output_item.done"
        ]
        return ResponsesAgentResponse(output=outputs,custom_outputs={})

    def predict_stream(self,request: ResponsesAgentRequest,custom_inputs: Optional[dict[str, Any]] = None,) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """Streaming prediction for MLflow interface."""

        cc_msgs = []
        for msg in request.input:
            cc_msgs.extend(self._responses_to_cc(msg.model_dump()))

        with CheckpointSaver(instance_name=self.lakebase_instance) as checkpointer:
            self.agent = create_agent(
                model=self.llm,
                middleware=self.middleware,
                tools=self.tools,
                checkpointer=checkpointer)
            
            for event in self.agent.stream({"messages": cc_msgs},config=request.custom_inputs,stream_mode=["updates"]):
                if event[0] == "updates":
                    for node_data in event[1].values():
                        for key in node_data:
                            try:
                                for item in self._langchain_to_responses(node_data[key]):
                                    yield ResponsesAgentStreamEvent(type="response.output_item.done",item=item)
                            except Exception as e:
                                print(e)
