from typing import TypedDict
from langchain.agents import create_agent
from langchain.agents.middleware import (
    dynamic_prompt,
    ModelRequest,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    ToolRetryMiddleware,
)
import datetime
import os
from databricks_langchain import (
    ChatDatabricks,
    UCFunctionToolkit,
    CheckpointSaver,
)
from utilities.mcp_tools import *
from configs.system_prompt import *
from databricks.sdk import WorkspaceClient
from utilities.mlflow_responses_agent import *
import mlflow
import yaml
from pathlib import Path
import asyncio
import json
import base64


# Enable MLflow autologging for LangChain
mlflow.langchain.autolog()


scope_name = os.environ['SECRETS_SCOPE_NAME']
client_id_key_name = os.environ['SECRETS_CLIENT_ID_KEY_NAME']
client_secret_key_name = os.environ['SECRETS_CLIEND_SECRET_KEY_NAME']
encoded_client_id = WorkspaceClient().secrets.get_secret(scope_name, client_id_key_name).value
encoded_client_secret = WorkspaceClient().secrets.get_secret(scope_name, client_secret_key_name).value
client_id = base64.b64decode(encoded_client_id).decode("utf-8")
client_secret = base64.b64decode(encoded_client_secret).decode("utf-8")

workspace_client = WorkspaceClient(
    host=os.environ['SECRETS_DATABRICKS_HOST'],
    client_id=client_id,
    client_secret=client_secret,
    auth_type="oauth-m2m",
)


mcp_tools = asyncio.run(
    create_mcp_tools(
        ws=workspace_client,
        managed_server_urls=json.loads(os.environ.get("MCP_SERVERS_MANAGED_MCP_SERVER_URLS")),
        custom_server_urls=json.loads(os.environ.get("MCP_SERVERS_CUSTOM_MCP_SERVER_URLS")),
    )
)


llm_gptoss = ChatDatabricks(endpoint=os.getenv("RESOURCES_LLM_ENDPOINT"), temperature=0.2, max_tokens=20000).bind_tools(mcp_tools)

@dynamic_prompt
def dynamic_system_prompt(request: ModelRequest) -> str:
    current_date = datetime.date.today()
    final_system_prompt = system_prompt_template.format(current_date=current_date)
    return final_system_prompt


middleware=[
        dynamic_system_prompt,
        ModelRetryMiddleware(max_retries=3, backoff_factor=2.0, initial_delay=1.0),
        ToolRetryMiddleware(max_retries=3, backoff_factor=2.0, initial_delay=1.0),
    ]

# Instantiate MLflow-compatible agent and register as model
# AGENT = LangGraphResponsesAgent(agent)
AGENT = LangGraphResponsesAgent(llm=llm_gptoss, middleware=middleware,tools=mcp_tools,lakebase_instance=os.environ.get("RESOURCES_LAKEBASE_INSTANCE"))
mlflow.models.set_model(AGENT)

# Test prediction (commented out for production)
# input = "hi"
# result = AGENT.predict({"input": [{"role": "user", "content": input}] ,  "custom_inputs": {"thread_id": "121"}})
