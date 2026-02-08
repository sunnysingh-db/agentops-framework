"""
LangChain Agent Entry Point for Databricks Model Serving

This module serves as the main entry point for deploying a LangChain-based AI agent
as a Databricks Model Serving endpoint. It orchestrates the following components:

1. Agent Configuration: Sets up middleware, retry logic, and dynamic prompts
2. MLflow Integration: Registers the agent for deployment and tracking
3. Environment Setup: Configures the agent using environment variables

Key Architecture Decisions:
- Tools are NOT created at module level (to support OBO authentication)
- Agent uses LangGraphResponsesAgent for MLflow Responses API compatibility
- Middleware stack provides dynamic prompts, retry logic, and error handling
- State persistence via Lakebase checkpointing for multi-turn conversations

Deployment Flow:
1. This file is loaded by MLflow during model serving initialization
2. The AGENT instance is registered with MLflow via set_model()
3. When requests arrive, AGENT.predict_stream() is called
4. Tools are created dynamically inside predict_stream() with user credentials

Environment Variables Required:
- RESOURCES_LAKEBASE_INSTANCE: Lakebase instance name for state persistence
- RESOURCES_LLM_ENDPOINT: Databricks Model Serving endpoint for the LLM
- MCP_SERVERS_MANAGED_MCP_SERVER_URLS: JSON list of managed MCP server URLs
- MCP_SERVERS_CUSTOM_MCP_SERVER_URLS: JSON list of custom MCP server URLs
- SECRETS_SCOPE_NAME: Databricks secret scope containing credentials
- SECRETS_CLIENT_ID_KEY_NAME: Key name for service principal client ID
- SECRETS_CLIEND_SECRET_KEY_NAME: Key name for service principal secret
- SECRETS_DATABRICKS_HOST: Databricks workspace URL
"""

# ============================================================================
# STANDARD LIBRARY IMPORTS
# ============================================================================
from typing import TypedDict  # For type hints with dictionary structures
import datetime               # For injecting current date into prompts
import os                     # For accessing environment variables
import asyncio                # For async operations (MCP tool creation)
import json                   # For parsing JSON environment variables
import base64                 # For decoding base64-encoded secrets
from pathlib import Path      # For file path operations (not used currently)

# ============================================================================
# THIRD-PARTY IMPORTS: LANGCHAIN
# ============================================================================
from langchain.agents import create_agent  # Factory for creating LangChain agents
from langchain.agents.middleware import (
    dynamic_prompt,           # Decorator for dynamic prompt injection
    ModelRequest,             # Type for middleware request objects
    ModelFallbackMiddleware,  # Fallback to alternative models on failure
    ModelRetryMiddleware,     # Retry logic for model API calls
    ToolRetryMiddleware,      # Retry logic for tool execution failures
)

# ============================================================================
# THIRD-PARTY IMPORTS: DATABRICKS
# ============================================================================
from databricks_langchain import (
    ChatDatabricks,      # Wrapper for Databricks-hosted LLM endpoints
    UCFunctionToolkit,   # Unity Catalog function tools (not used in this implementation)
    CheckpointSaver,     # Lakebase-backed conversation state persistence
)
from databricks.sdk import WorkspaceClient  # Databricks SDK for API access
from databricks_ai_bridge import ModelServingUserCredentials  # OBO authentication

# ============================================================================
# THIRD-PARTY IMPORTS: MLFLOW
# ============================================================================
import mlflow  # MLflow for model tracking, logging, and deployment
import yaml    # YAML parsing (not used currently, but available for config files)

# ============================================================================
# LOCAL IMPORTS
# ============================================================================
# Import MCP tools creation utilities
from utilities.mcp_tools import *

# Import system prompt template for agent instructions
from configs.system_prompt import *

# Import custom MLflow ResponsesAgent implementation
from utilities.mlflow_responses_agent import *


# ============================================================================
# MLFLOW AUTOLOGGING CONFIGURATION
# ============================================================================
# Enable automatic logging of LangChain agent runs to MLflow
# This captures:
# - Agent inputs and outputs
# - Tool calls and results
# - Execution traces and timing
# - Model parameters and configurations
mlflow.langchain.autolog()


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def dummy_cache_vs_func():
    """
    Placeholder function for retrieving cached context or vector search results.
    
    In a production implementation, this function would:
    - Query a vector search index for relevant context
    - Retrieve cached data from a database or cache layer
    - Fetch real-time metrics or statistics
    - Perform any pre-processing needed for the prompt
    
    Returns:
        str: Context string to be injected into the system prompt
        
    Example Production Implementation:
        def get_cached_context():
            # Query vector search for relevant documents
            results = vector_search_client.search(query="recent orders")
            
            # Aggregate results
            order_count = len(results)
            
            # Return formatted context
            return f"There are currently {order_count} active food orders"
    
    Current Behavior:
        Returns a static string for demonstration purposes.
    """
    return "There are curently total 10 Food orders"


# ============================================================================
# MIDDLEWARE CONFIGURATION
# ============================================================================

@dynamic_prompt
def dynamic_system_prompt(request: ModelRequest) -> str:
    """
    Dynamic system prompt middleware that injects runtime context into prompts.
    
    This middleware function is executed before each agent invocation to:
    1. Inject the current date for time-aware responses
    2. Add cached context or real-time data to the prompt
    3. Customize the system prompt based on request parameters
    
    The @dynamic_prompt decorator ensures this function is called at runtime,
    allowing the prompt to adapt to current conditions rather than being static.
    
    Args:
        request (ModelRequest): The incoming request object containing:
            - messages: Conversation history
            - metadata: Request-specific parameters
            - config: Agent configuration
    
    Returns:
        str: The fully formatted system prompt with injected context
        
    Architecture:
        - system_prompt_template: Defined in configs/system_prompt.py
        - Template uses .format() for variable substitution
        - Variables: {current_date}, {cache_context}, and any others defined
    
    Example:
        If system_prompt_template is:
        "You are a helpful assistant. Today is {current_date}. {cache_context}"
        
        This function returns:
        "You are a helpful assistant. Today is 2024-02-08. There are currently 10 Food orders"
    
    Use Cases:
        - Time-sensitive responses (e.g., "What's today's date?")
        - Context-aware assistance (e.g., current order counts, inventory levels)
        - Personalized prompts based on user data
        - A/B testing different prompt variations
    """
    # Get the current date for time-aware responses
    current_date = datetime.date.today()
    
    # Retrieve cached context or real-time data
    # In production, this might query a database, vector search, or cache
    cache_response = dummy_cache_vs_func()
    
    # Format the system prompt template with runtime values
    # The template is imported from configs/system_prompt.py
    final_system_prompt = system_prompt_template.format(
        current_date=current_date,
        cache_context=cache_response
    )
    
    return final_system_prompt


# ============================================================================
# MIDDLEWARE STACK DEFINITION
# ============================================================================
# Define the middleware pipeline that processes every agent request
# Middleware is executed in order from top to bottom

middleware = [
    # -------------------------------------------------------------------------
    # 1. Dynamic System Prompt Injection
    # -------------------------------------------------------------------------
    # Injects runtime context (date, cached data) into the system prompt
    # Executed first to ensure all subsequent processing has the correct prompt
    dynamic_system_prompt,
    
    # -------------------------------------------------------------------------
    # 2. Model Retry Middleware
    # -------------------------------------------------------------------------
    # Handles transient failures when calling the LLM endpoint
    # Configuration:
    #   - max_retries=3: Retry up to 3 times on failure
    #   - backoff_factor=2.0: Wait time doubles after each retry (exponential backoff)
    #   - initial_delay=1.0: Start with 1 second delay before first retry
    # 
    # Retry Schedule:
    #   - 1st retry: after 1 second
    #   - 2nd retry: after 2 seconds (1 * 2.0)
    #   - 3rd retry: after 4 seconds (2 * 2.0)
    #
    # Use Cases:
    #   - Network timeouts
    #   - Rate limiting (429 errors)
    #   - Temporary service unavailability (503 errors)
    ModelRetryMiddleware(max_retries=3, backoff_factor=2.0, initial_delay=1.0),
    
    # -------------------------------------------------------------------------
    # 3. Tool Retry Middleware
    # -------------------------------------------------------------------------
    # Handles failures when executing tools (MCP tools, UC functions, etc.)
    # Configuration: Same as ModelRetryMiddleware
    #
    # Use Cases:
    #   - Tool API timeouts
    #   - Transient database connection issues
    #   - Rate limiting on external APIs
    #   - Temporary resource unavailability
    ToolRetryMiddleware(max_retries=3, backoff_factor=2.0, initial_delay=1.0),
]


# ============================================================================
# AGENT INSTANTIATION
# ============================================================================
# Create the main agent instance that will handle all prediction requests
# This instance is registered with MLflow and becomes the deployed model

AGENT = LangGraphResponsesAgent(
    # -------------------------------------------------------------------------
    # Middleware Stack
    # -------------------------------------------------------------------------
    # The middleware pipeline defined above is passed to the agent
    # Each middleware component will process requests/responses in order
    middleware=middleware,
    
    # -------------------------------------------------------------------------
    # Lakebase Instance for State Persistence
    # -------------------------------------------------------------------------
    # Lakebase provides PostgreSQL-compatible storage for conversation state
    # The instance name is retrieved from environment variables set during deployment
    # 
    # Format: "catalog.schema.instance_name"
    # Example: "main.agents.my_agent_checkpoints"
    #
    # State Management:
    #   - Each conversation has a unique thread_id
    #   - Checkpoints store message history, tool results, and agent state
    #   - Enables multi-turn conversations with memory
    #   - Survives endpoint restarts and scaling events
    lakebase_instance=os.environ.get("RESOURCES_LAKEBASE_INSTANCE")
)

# Note: Tools are NOT passed here!
# Tools are created dynamically inside predict_stream() to support OBO authentication
# This is critical because:
# 1. OBO requires user credentials from the request context
# 2. Request context is only available during prediction execution
# 3. Module-level tool creation would fail with authentication errors


# ============================================================================
# MLFLOW MODEL REGISTRATION
# ============================================================================
# Register the agent instance as an MLflow model for deployment
# This makes the AGENT instance the entry point for all prediction requests

mlflow.models.set_model(AGENT)

# What happens after this:
# 1. MLflow wraps the AGENT instance for serving
# 2. Incoming requests are routed to AGENT.predict() or AGENT.predict_stream()
# 3. The agent handles message conversion, tool creation, and response generation
# 4. MLflow handles serialization, logging, and endpoint management

# Deployment Process:
# 1. This file is packaged with dependencies and uploaded to MLflow
# 2. MLflow creates a model serving endpoint
# 3. The endpoint loads this module and retrieves the AGENT via set_model()
# 4. Requests are processed by the AGENT's predict/predict_stream methods

# Testing Locally (Uncomment for development):
# if __name__ == "__main__":
#     # Example test prediction
#     test_input = {
#         "input": [{"role": "user", "content": "Hello, how are you?"}],
#         "custom_inputs": {"thread_id": "test-thread-123"}
#     }
#     
#     # Run prediction
#     result = AGENT.predict(test_input)
#     print(result)
