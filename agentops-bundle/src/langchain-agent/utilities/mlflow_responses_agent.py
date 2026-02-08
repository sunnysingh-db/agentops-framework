"""
MLflow Responses Agent for LangChain Integration

This module implements a custom MLflow ResponsesAgent that integrates LangChain agents
with Databricks Model Serving. It handles:
- On-Behalf-Of (OBO) user authentication for secure resource access
- Machine-to-Machine (M2M) authentication for system-level operations
- Message format conversion between MLflow Responses API and LangChain
- Streaming and batch prediction interfaces
- Stateful conversation management using Lakebase checkpointing

Key Concepts:
- OBO Authentication: Allows the agent to access resources using end-user credentials
- M2M Authentication: System-level access using service principal credentials
- Responses API: MLflow's standardized format for agent interactions
- MCP Tools: Model Context Protocol tools for accessing Databricks resources
"""

import mlflow
from databricks_langchain import (
    ChatDatabricks,           # Databricks-hosted LLM endpoint wrapper
    UCFunctionToolkit,        # Unity Catalog function tools (not used in this implementation)
    CheckpointSaver,          # Lakebase-backed conversation state persistence
)
from typing import Any, Generator, Literal, Optional
from mlflow.pyfunc import ResponsesAgent  # Base class for MLflow agent interface
from mlflow.types.responses import (
    ResponsesAgentRequest,      # Input format for agent requests
    ResponsesAgentResponse,     # Output format for batch predictions
    ResponsesAgentStreamEvent,  # Output format for streaming predictions
)
from langchain.agents import create_agent  # Factory function to create LangChain agents
from langchain_core.messages import AIMessageChunk
import json
import uuid
import base64
import os
import asyncio

# Databricks-specific imports for authentication
from databricks_ai_bridge import ModelServingUserCredentials  # OBO authentication strategy
from databricks.sdk import WorkspaceClient                    # Databricks SDK client

# Import MCP tools creation utility
from .mcp_tools import create_mcp_tools


# ============================================================================
# ENVIRONMENT CONFIGURATION
# ============================================================================
# These environment variables are set during model deployment and contain
# references to Databricks secrets for secure credential management

# Secret scope name containing service principal credentials
scope_name = os.environ['SECRETS_SCOPE_NAME']

# Key names for retrieving credentials from the secret scope
client_id_key_name = os.environ['SECRETS_CLIENT_ID_KEY_NAME']
client_secret_key_name = os.environ['SECRETS_CLIEND_SECRET_KEY_NAME']


# ============================================================================
# CREDENTIAL RETRIEVAL (M2M Authentication)
# ============================================================================
# Fetch service principal credentials from Databricks secrets for system-level
# authentication. These credentials are base64-encoded for security.
# Note: This WorkspaceClient() uses default authentication (not OBO)

# Retrieve base64-encoded credentials from secret scope
encoded_client_id = WorkspaceClient().secrets.get_secret(scope_name, client_id_key_name).value
encoded_client_secret = WorkspaceClient().secrets.get_secret(scope_name, client_secret_key_name).value

# Decode credentials from base64 to plaintext
client_id = base64.b64decode(encoded_client_id).decode("utf-8")
client_secret = base64.b64decode(encoded_client_secret).decode("utf-8")


# ============================================================================
# TOOL CREATION FUNCTION
# ============================================================================
def create_tools():
    """
    Create MCP (Model Context Protocol) tools with dual authentication strategies.
    
    This function initializes tools that can access Databricks resources using two
    different authentication methods:
    1. M2M (Machine-to-Machine): System-level access using service principal
    2. OBO (On-Behalf-Of): User-level access using end-user credentials
    
    CRITICAL: This function MUST be called inside predict() or predict_stream()
    methods, NOT at module import time. OBO authentication requires the request
    context which is only available during prediction execution.
    
    Returns:
        list: Combined list of MCP tools with both M2M and OBO authentication
        
    Raises:
        ValueError: If called outside of predict/predict_stream context (OBO will fail)
        
    Architecture:
        - Custom MCP servers use M2M auth (system credentials)
        - Managed MCP servers use OBO auth (user credentials)
        - This separation ensures proper access control and security
    """
    
    # -------------------------------------------------------------------------
    # M2M Authentication Setup (System-Level)
    # -------------------------------------------------------------------------
    # Create a WorkspaceClient with OAuth M2M authentication using service
    # principal credentials. This client has system-level permissions and is
    # used for accessing custom MCP servers that don't require user context.
    workspace_client = WorkspaceClient(
        host=os.environ['SECRETS_DATABRICKS_HOST'],  # Databricks workspace URL
        client_id=client_id,                          # Service principal client ID
        client_secret=client_secret,                  # Service principal secret
        auth_type="oauth-m2m",                        # Machine-to-Machine OAuth flow
    )

    # -------------------------------------------------------------------------
    # OBO Authentication Setup (User-Level)
    # -------------------------------------------------------------------------
    # Create a WorkspaceClient with OBO authentication. This client inherits
    # the end-user's permissions and can only access resources the user has
    # permission to access. This is critical for security and compliance.
    # 
    # IMPORTANT: ModelServingUserCredentials() extracts user credentials from
    # the current request context, which is why this MUST be called inside
    # predict/predict_stream methods.
    obo_workspace_client = WorkspaceClient(
        credentials_strategy=ModelServingUserCredentials()
    )

    # -------------------------------------------------------------------------
    # Create Custom MCP Tools (M2M Authentication)
    # -------------------------------------------------------------------------
    # Custom MCP servers are typically internal tools or services that use
    # system-level authentication. These tools don't require user-specific
    # permissions and operate with the service principal's access rights.
    mcp_tools_custom = asyncio.run(
        create_mcp_tools(
            ws=workspace_client,  # Use M2M authenticated client
            managed_server_urls=None,  # No managed servers for this call
            custom_server_urls=json.loads(
                os.environ.get("MCP_SERVERS_CUSTOM_MCP_SERVER_URLS")
            ),
        )
    )

    # -------------------------------------------------------------------------
    # Create Managed MCP Tools (OBO Authentication)
    # -------------------------------------------------------------------------
    # Managed MCP servers are Databricks-provided services (Genie, Vector Search,
    # UC Functions, etc.) that require user-level permissions. These tools
    # respect Unity Catalog access controls and data governance policies.
    mcp_tools_managed = asyncio.run(
        create_mcp_tools(
            ws=obo_workspace_client,  # Use OBO authenticated client
            managed_server_urls=json.loads(
                os.environ.get("MCP_SERVERS_MANAGED_MCP_SERVER_URLS")
            ),
            custom_server_urls=None,  # No custom servers for this call
        )
    )

    # Combine both tool sets and return
    mcp_tools = mcp_tools_custom + mcp_tools_managed
    return mcp_tools


# ============================================================================
# LANGCHAIN RESPONSES AGENT CLASS
# ============================================================================
class LangGraphResponsesAgent(ResponsesAgent):
    """
    Custom MLflow ResponsesAgent implementation for LangChain integration.
    
    This class bridges MLflow's Responses API format with LangChain's agent
    framework, enabling deployment of LangChain agents as Databricks Model
    Serving endpoints with full support for:
    - Streaming and batch predictions
    - Stateful conversations with checkpointing
    - Tool calling and function execution
    - OBO authentication for secure resource access
    
    Attributes:
        middleware (list): LangChain middleware stack for prompt injection,
                          retry logic, and other pre/post-processing
        lakebase_instance (str): Name of the Lakebase instance for storing
                                conversation checkpoints
        llm (ChatDatabricks): Databricks LLM endpoint wrapper for model inference
        agent: LangChain agent instance (created per request in predict_stream)
    
    Message Flow:
        1. MLflow Responses API format (input) → LangChain ChatCompletion format
        2. LangChain agent processes messages with tools
        3. LangChain ChatCompletion format → MLflow Responses API format (output)
    """
    
    def __init__(self, middleware, lakebase_instance):
        """
        Initialize the LangGraphResponsesAgent.
        
        Args:
            middleware (list): List of LangChain middleware components for
                             request/response processing (e.g., dynamic prompts,
                             retry logic, fallback strategies)
            lakebase_instance (str): Fully qualified name of the Lakebase instance
                                   (e.g., "catalog.schema.instance_name") used
                                   for persisting conversation state
        
        Note:
            The LLM is initialized here but tools are NOT bound at this stage.
            Tools are created and bound dynamically in predict_stream() to
            support OBO authentication.
        """
        self.middleware = middleware
        self.lakebase_instance = lakebase_instance
        
        # Initialize the Databricks LLM endpoint
        # - endpoint: Name of the Model Serving endpoint hosting the LLM
        # - temperature: Controls randomness (0.2 = more focused/deterministic)
        # - max_tokens: Maximum length of generated responses
        self.llm = ChatDatabricks(
            endpoint=os.getenv("RESOURCES_LLM_ENDPOINT"),
            temperature=0.2,
            max_tokens=20000
        )

    # ========================================================================
    # MESSAGE FORMAT CONVERSION: RESPONSES API → LANGCHAIN
    # ========================================================================
    def _responses_to_cc(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Convert MLflow Responses API message format to LangChain ChatCompletion format.
        
        The Responses API uses a structured format with explicit message types,
        while LangChain uses the OpenAI ChatCompletion format. This method
        handles the conversion for all message types.
        
        Args:
            message (dict): A single message in Responses API format with a
                          'type' field indicating the message category
        
        Returns:
            list[dict]: List of messages in ChatCompletion format (usually
                       contains one message, but can be multiple for complex types)
        
        Supported Message Types:
            - function_call: Tool invocation request from the LLM
            - message: Standard text message (user or assistant)
            - reasoning: Internal reasoning/thinking from the LLM
            - function_call_output: Result from tool execution
        """
        msg_type = message.get("type")
        
        # ---------------------------------------------------------------------
        # Function Call: LLM requesting to invoke a tool
        # ---------------------------------------------------------------------
        if msg_type == "function_call":
            return [
                {
                    "role": "assistant",
                    "content": "tool call",  # Placeholder content
                    "tool_calls": [
                        {
                            "id": message["call_id"],           # Unique call identifier
                            "type": "function",                 # Always "function" for tools
                            "function": {
                                "arguments": message["arguments"],  # JSON string of args
                                "name": message["name"],            # Tool/function name
                            },
                        }
                    ],
                }
            ]
        
        # ---------------------------------------------------------------------
        # Message: Standard text content (can have multiple content blocks)
        # ---------------------------------------------------------------------
        elif msg_type == "message" and isinstance(message["content"], list):
            # Handle multi-part messages (e.g., text + images)
            return [
                {"role": message["role"], "content": content["text"]}
                for content in message["content"]
            ]
        
        # ---------------------------------------------------------------------
        # Reasoning: Internal LLM reasoning/chain-of-thought
        # ---------------------------------------------------------------------
        elif msg_type == "reasoning":
            # Serialize reasoning summary as JSON string
            return [{
                "role": "assistant",
                "content": json.dumps(message["summary"])
            }]
        
        # ---------------------------------------------------------------------
        # Function Call Output: Result from tool execution
        # ---------------------------------------------------------------------
        elif msg_type == "function_call_output":
            return [
                {
                    "role": "tool",                          # Special role for tool results
                    "content": message["output"],            # Tool execution result
                    "tool_call_id": message["call_id"],      # Links to original call
                }
            ]
        
        # ---------------------------------------------------------------------
        # Fallback: Pass through compatible fields
        # ---------------------------------------------------------------------
        # For any other message types, extract only ChatCompletion-compatible fields
        compatible_keys = ["role", "content", "name", "tool_calls", "tool_call_id"]
        filtered = {k: v for k, v in message.items() if k in compatible_keys}
        return [filtered] if filtered else []

    def _prep_msgs_for_cc_llm(self, responses_input) -> list[dict[str, Any]]:
        """
        Prepare a batch of Responses API messages for LangChain processing.
        
        This is a convenience method that converts an entire conversation
        history from Responses format to ChatCompletion format.
        
        Args:
            responses_input: List of messages in Responses API format
        
        Returns:
            list[dict]: Flattened list of messages in ChatCompletion format
        
        Note:
            Currently not used in the main prediction flow, but provided for
            potential batch processing scenarios.
        """
        cc_msgs = []
        for msg in responses_input:
            cc_msgs.extend(self._responses_to_cc(msg.model_dump()))
        return cc_msgs

    # ========================================================================
    # MESSAGE FORMAT CONVERSION: LANGCHAIN → RESPONSES API
    # ========================================================================
    def _langchain_to_responses(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Convert LangChain ChatCompletion messages to MLflow Responses API format.
        
        This is the reverse conversion of _responses_to_cc, transforming
        LangChain agent outputs back into the Responses API format expected
        by MLflow Model Serving.
        
        Args:
            messages (list[dict]): List of LangChain messages (BaseMessage objects)
        
        Returns:
            list[dict]: List of messages in Responses API format
        
        Message Type Mapping:
            - "ai" (assistant) → text output or function_call items
            - "tool" → function_call_output items
            - "user" → passed through unchanged
        """
        for message in messages:
            # Convert LangChain message object to dictionary
            message = message.model_dump()
            role = message["type"]
            
            # -----------------------------------------------------------------
            # AI Message: Assistant response (text or tool calls)
            # -----------------------------------------------------------------
            if role == "ai":
                # Check if the message contains tool calls
                if tool_calls := message.get("tool_calls"):
                    # Convert each tool call to a function_call item
                    return [
                        self.create_function_call_item(
                            id=message.get("id") or str(uuid.uuid4()),
                            call_id=tool_call["id"],
                            name=tool_call["name"],
                            arguments=json.dumps(tool_call["args"]),  # Serialize args
                        )
                        for tool_call in tool_calls
                    ]
                else:
                    # Regular text response from the assistant
                    return [
                        self.create_text_output_item(
                            text=message["content"],
                            id=message.get("id") or str(uuid.uuid4()),
                        )
                    ]
            
            # -----------------------------------------------------------------
            # Tool Message: Result from tool execution
            # -----------------------------------------------------------------
            elif role == "tool":
                return [
                    self.create_function_call_output_item(
                        call_id=message["tool_call_id"],  # Links to original call
                        output=message["content"],         # Tool execution result
                    )
                ]
            
            # -----------------------------------------------------------------
            # User Message: Pass through unchanged
            # -----------------------------------------------------------------
            elif role == "user":
                return [message]

    # ========================================================================
    # PREDICTION INTERFACE: BATCH MODE
    # ========================================================================
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """
        Batch prediction interface for MLflow Model Serving.
        
        This method processes a complete request and returns all outputs at once
        (non-streaming). Internally, it uses predict_stream() and collects all
        events before returning.
        
        Args:
            request (ResponsesAgentRequest): MLflow request containing:
                - input: List of conversation messages
                - custom_inputs: Optional metadata (e.g., thread_id for state)
        
        Returns:
            ResponsesAgentResponse: Complete response with all output items
        
        Use Cases:
            - Batch processing of multiple requests
            - Scenarios where streaming is not required
            - Testing and debugging
        
        Note:
            For production use with user-facing applications, prefer
            predict_stream() for better user experience and lower latency.
        """
        # Collect all streaming events and filter for completed output items
        outputs = [
            event.item
            for event in self.predict_stream(request)
            if event.type == "response.output_item.done"
        ]
        
        # Return batch response with all outputs
        return ResponsesAgentResponse(output=outputs, custom_outputs={})

    # ========================================================================
    # PREDICTION INTERFACE: STREAMING MODE
    # ========================================================================
    def predict_stream(
        self,
        request: ResponsesAgentRequest,
        custom_inputs: Optional[dict[str, Any]] = None,
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """
        Streaming prediction interface for MLflow Model Serving.
        
        This is the core prediction method that:
        1. Converts input messages from Responses API to LangChain format
        2. Creates tools with OBO authentication (CRITICAL: done at runtime)
        3. Initializes the LangChain agent with tools and checkpointing
        4. Streams agent execution events back to the client
        5. Converts output messages from LangChain to Responses API format
        
        Args:
            request (ResponsesAgentRequest): MLflow request containing:
                - input: List of conversation messages in Responses API format
                - custom_inputs: Optional dict with metadata like thread_id
            custom_inputs (Optional[dict]): Additional custom inputs (not used)
        
        Yields:
            ResponsesAgentStreamEvent: Stream events containing output items
                                      as they are generated by the agent
        
        State Management:
            - thread_id: Used to maintain conversation state across requests
            - If not provided, a new UUID is generated (new conversation)
            - Checkpoints are stored in Lakebase for persistence
        
        Error Handling:
            - Errors during message conversion are caught and printed
            - Agent continues processing remaining events
        
        Performance:
            - Streaming provides lower latency for first token
            - Better user experience for long-running agent tasks
            - Allows client-side cancellation
        """
        
        # ---------------------------------------------------------------------
        # Initialize Thread ID for State Management
        # ---------------------------------------------------------------------
        # If no thread_id is provided, generate a new one for this conversation
        # The thread_id is used by CheckpointSaver to maintain state across turns
        if request.custom_inputs is None:
            request.custom_inputs = {"thread_id": str(uuid.uuid4())}
        
        # ---------------------------------------------------------------------
        # Convert Input Messages: Responses API → LangChain Format
        # ---------------------------------------------------------------------
        # Transform all input messages from MLflow Responses format to
        # LangChain ChatCompletion format for agent processing
        cc_msgs = []
        for msg in request.input:
            cc_msgs.extend(self._responses_to_cc(msg.model_dump()))

        # ---------------------------------------------------------------------
        # Create Tools with OBO Authentication
        # ---------------------------------------------------------------------
        # CRITICAL: Tools are created here (inside predict_stream) to ensure
        # OBO authentication works correctly. The request context containing
        # user credentials is only available during prediction execution.
        tools = create_tools()

        # ---------------------------------------------------------------------
        # Initialize Agent with Checkpointing
        # ---------------------------------------------------------------------
        # Use CheckpointSaver as a context manager to handle Lakebase connection
        # lifecycle. The checkpointer persists conversation state between requests.
        with CheckpointSaver(instance_name=self.lakebase_instance) as checkpointer:
            
            # Create the LangChain agent with:
            # - model: LLM with tools bound for function calling
            # - middleware: Pre/post-processing pipeline
            # - tools: MCP tools for accessing Databricks resources
            # - checkpointer: State persistence for multi-turn conversations
            self.agent = create_agent(
                model=self.llm.bind_tools(tools),  # Bind tools to LLM for function calling
                middleware=self.middleware,         # Apply middleware stack
                tools=tools,                        # Provide tools for execution
                checkpointer=checkpointer           # Enable state persistence
            )
            
            # -----------------------------------------------------------------
            # Stream Agent Execution
            # -----------------------------------------------------------------
            # Stream agent execution with:
            # - messages: Conversation history in ChatCompletion format
            # - config: Thread ID for state management
            # - stream_mode: ["updates"] returns node-level updates
            for event in self.agent.stream(
                {"messages": cc_msgs},
                config=request.custom_inputs,
                stream_mode=["updates"]
            ):
                # Check if this is an update event (not other event types)
                if event[0] == "updates":
                    # Iterate through all node updates in this event
                    for node_data in event[1].values():
                        # Each node can have multiple keys (e.g., "messages", "tools")
                        for key in node_data:
                            try:
                                # Convert LangChain messages to Responses API format
                                for item in self._langchain_to_responses(node_data[key]):
                                    # Yield each output item as a stream event
                                    yield ResponsesAgentStreamEvent(
                                        type="response.output_item.done",
                                        item=item
                                    )
                            except Exception as e:
                                # Log conversion errors but continue processing
                                # This prevents one bad message from breaking the stream
                                print(f"Error converting message: {e}")
