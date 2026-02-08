"""
Model Deployment Orchestrator for Databricks Agent Framework

This module handles the complete deployment lifecycle of a LangChain agent to
Databricks Model Serving. It orchestrates:

1. Resource Discovery: Automatically discovers and registers Databricks resources
   (Genie spaces, vector search indexes, tables, endpoints) that the agent needs
2. Authentication Configuration: Sets up both system-level (M2M) and user-level (OBO)
   authentication policies for secure resource access
3. MLflow Logging: Packages the agent code with dependencies and logs to MLflow
4. Pre-deployment Validation: Tests the model before deployment to catch issues early
5. Unity Catalog Registration: Registers the model in Unity Catalog for governance
6. Endpoint Deployment: Deploys the model to a Model Serving endpoint with auto-scaling

Key Features:
- Environment-based configuration (DEV/PROD)
- Automatic resource discovery from MCP server URLs
- Comprehensive authentication policy setup
- Dependency version pinning for reproducibility
- Pre-deployment testing to validate functionality
- Unity Catalog integration for model governance

Deployment Flow:
config.yaml → Resource Discovery → MLflow Logging → Validation → UC Registration → Endpoint Deployment

Authentication Architecture:
- SystemAuthPolicy: Grants agent access to specific resources (tables, endpoints, etc.)
- UserAuthPolicy: Defines API scopes for on-behalf-of-user operations
- Combined policy ensures least-privilege access with proper governance
"""


def deploy_model(config, agent_code, env_configs, env, spark):
    """
    Deploy a LangChain agent to Databricks Model Serving with full resource discovery.
    
    This function orchestrates the complete deployment pipeline:
    1. Loads environment-specific configuration (DEV or PROD)
    2. Discovers and registers all Databricks resources the agent needs
    3. Configures authentication policies for secure access
    4. Logs the model to MLflow with dependencies
    5. Validates the model works correctly
    6. Registers the model in Unity Catalog
    7. Deploys to a Model Serving endpoint
    
    Args:
        config (dict): Configuration dictionary loaded from config.yaml containing:
            - DEV/PROD sections with environment-specific settings
            - MCP_SERVERS: Managed and custom MCP server URLs
            - RESOURCES: LLM endpoint, Lakebase instance names
            - LOGGING: Catalog, schema, model, and endpoint names
        
        agent_code (str): Path to the agent.py file that defines the agent logic
            Example: "agent.py"
        
        env_configs (dict): Environment variables to pass to the deployed endpoint
            These are set as environment variables in the serving container
            Example: {"LOG_LEVEL": "INFO", "TIMEOUT": "300"}
        
        env (str): Target environment - either "DEV" or "PROD"
            Determines which configuration section to load
        
        spark (SparkSession): Active Spark session for querying metadata
            Used to discover vector search indexes from information_schema
    
    Returns:
        Deployment: Databricks deployment object containing endpoint information
    
    Raises:
        ValueError: If env is not "DEV" or "PROD"
        MLflowException: If model logging or registration fails
        Exception: If deployment to endpoint fails
    
    Example:
        >>> from utilities.deploy import deploy_model
        >>> import yaml
        >>> 
        >>> # Load configuration
        >>> with open("configs/config.yaml") as f:
        >>>     config = yaml.safe_load(f)
        >>> 
        >>> # Deploy to DEV environment
        >>> deployment = deploy_model(
        >>>     config=config,
        >>>     agent_code="agent.py",
        >>>     env_configs={"LOG_LEVEL": "DEBUG"},
        >>>     env="DEV",
        >>>     spark=spark
        >>> )
    """
    
    # ========================================================================
    # IMPORT DEPENDENCIES
    # ========================================================================
    # Imports are done inside the function to avoid circular dependencies
    # and to ensure they're only loaded when deployment is triggered
    
    import mlflow  # MLflow for model tracking and deployment
    from databricks_langchain import UnityCatalogTool, VectorSearchRetrieverTool
    from mlflow.models.resources import (
        DatabricksTable,              # Represents a Unity Catalog table
        DatabricksServingEndpoint,    # Represents a Model Serving endpoint
        DatabricksLakebase,           # Represents a Lakebase instance
        DatabricksVectorSearchIndex,  # Represents a Vector Search index
        DatabricksGenieSpace          # Represents a Genie space
    )
    from pkg_resources import get_distribution  # For getting installed package versions
    from databricks.agents import deploy        # Databricks agent deployment utility
    from databricks.sdk import WorkspaceClient  # Databricks SDK for API access
    import json                                 # For parsing JSON strings
    import uuid                                 # For generating unique IDs
    import re                                   # For regex pattern matching
    from mlflow.models.auth_policy import (
        AuthPolicy,        # Combined authentication policy
        SystemAuthPolicy,  # System-level resource access policy
        UserAuthPolicy     # User-level API scope policy
    )

    # ========================================================================
    # ENVIRONMENT CONFIGURATION LOADING
    # ========================================================================
    # Load the appropriate configuration section based on the target environment
    # This allows different settings for development vs production deployments
    
    if env == "DEV":
        # Load development environment configuration
        # Typically uses smaller compute, test data, and relaxed policies
        config_loaded = config.get("DEV", {})
    elif env == "PROD":
        # Load production environment configuration
        # Uses production compute, real data, and strict governance policies
        config_loaded = config.get("PROD", {})
    else:
        # Invalid environment specified - fail fast with clear error
        raise ValueError("Invalid environment. Must be 'DEV' or 'PROD'")
    
    # ========================================================================
    # RESOURCE DISCOVERY INITIALIZATION
    # ========================================================================
    # Initialize lists to collect all Databricks resources the agent needs
    # These resources will be registered with SystemAuthPolicy to grant access
    
    resources = []  # All discovered resources (Genie spaces, indexes, tables, endpoints)
    tables = []     # Accumulator for tables from all Genie spaces
    
    # ========================================================================
    # MCP SERVER URL PARSING AND RESOURCE DISCOVERY
    # ========================================================================
    # Parse managed MCP server URLs to discover what resources the agent needs
    # MCP URLs follow patterns that encode resource information:
    # - /genie/{space_id} → Genie space and its associated tables
    # - /vector-search/{catalog}/{schema} → Vector search indexes in that schema
    # - /functions/{catalog}/{schema} → UC functions in that schema
    
    for url in config_loaded['MCP_SERVERS']['MANAGED_MCP_SERVER_URLS']:
        
        # --------------------------------------------------------------------
        # GENIE SPACE DISCOVERY
        # --------------------------------------------------------------------
        # Pattern: /genie/{space_id} where space_id is a hexadecimal UUID
        # Example: /genie/01ef8b2c3d4e5f6a7b8c9d0e1f2a3b4c
        match_genie = re.search(r"/genie/([0-9a-f]+)", url)
        
        if match_genie:
            # Extract the Genie space ID from the URL
            space_id = match_genie.group(1)
            
            # Register the Genie space as a required resource
            # This grants the agent permission to query this Genie space
            resources.append(DatabricksGenieSpace(space_id))
            
            # Fetch Genie space metadata to discover associated tables
            # include_serialized_space=True returns the full space configuration
            genie_metadata = WorkspaceClient().genie.get_space(
                space_id,
                include_serialized_space=True
            ).serialized_space
            
            # Parse the serialized space JSON to extract data source information
            table_metadata = json.loads(genie_metadata)['data_sources']
            
            # Extract fully qualified table names from the data sources
            # Format: catalog.schema.table_name
            space_tables = [table['identifier'] for table in table_metadata['tables']]
            
            # Add these tables to the accumulator for later registration
            tables.extend(space_tables)
        
        # --------------------------------------------------------------------
        # VECTOR SEARCH INDEX AND UC FUNCTION DISCOVERY
        # --------------------------------------------------------------------
        # Pattern: /vector-search/{catalog}/{schema} or /functions/{catalog}/{schema}
        # Example: /vector-search/main/my_schema
        match_vs_functions = re.search(r"/(?:vector-search|functions)/([^/]+)/([^/]+)", url)
        
        if match_vs_functions:
            # Extract catalog and schema names from the URL
            catalog_name = match_vs_functions.group(1)
            schema_name = match_vs_functions.group(2)
            
            # Query information_schema to discover vector search indexes
            # Vector search indexes are stored as FOREIGN tables with specific comments
            query = f"""
                SELECT 
                    table_catalog,
                    table_schema,
                    table_name
                FROM {catalog_name}.information_schema.tables
                WHERE table_schema = '{schema_name}'
                    AND table_type = 'FOREIGN'
                    AND (comment LIKE '%Vector Index%' OR comment LIKE '%vector search%')
                ORDER BY table_name
            """
            
            # Execute the query using the provided Spark session
            indices = spark.sql(query).collect()
            
            # Register each discovered vector search index as a resource
            for idx in indices:
                # Construct fully qualified index name: catalog.schema.table_name
                index_name = f"{idx.table_catalog}.{idx.table_schema}.{idx.table_name}"
                resources.append(DatabricksVectorSearchIndex(index_name))

    # ========================================================================
    # TABLE RESOURCE REGISTRATION
    # ========================================================================
    # Register all tables discovered from Genie spaces as resources
    # This grants the agent read access to these tables
    
    for table in tables:
        resources.append(DatabricksTable(table))

    # ========================================================================
    # ADDITIONAL RESOURCE REGISTRATION
    # ========================================================================
    # Register other required resources that aren't discovered from MCP URLs
    
    # Register the LLM endpoint the agent will use for inference
    # This grants the agent permission to call this serving endpoint
    resources.append(
        DatabricksServingEndpoint(config_loaded['RESOURCES']['LLM_ENDPOINT'])
    )
    
    # Register the Lakebase instance for conversation state persistence
    # This grants the agent permission to read/write checkpoint data
    resources.append(
        DatabricksLakebase(
            database_instance_name=config_loaded['RESOURCES']['LAKEBASE_INSTANCE']
        )
    )

    # ========================================================================
    # AUTHENTICATION POLICY CONFIGURATION
    # ========================================================================
    
    # ------------------------------------------------------------------------
    # System Authentication Policy (M2M)
    # ------------------------------------------------------------------------
    # Defines which Databricks resources the agent can access using system
    # credentials (service principal). This is the "allow list" of resources.
    # 
    # Resources included:
    # - All discovered Genie spaces and their tables
    # - All discovered vector search indexes
    # - The LLM serving endpoint
    # - The Lakebase instance for checkpointing
    systemAuthPolicy = SystemAuthPolicy(resources=resources)
    
    # ------------------------------------------------------------------------
    # User Authentication Policy (OBO)
    # ------------------------------------------------------------------------
    # Defines which Databricks API scopes the agent can access on behalf of
    # the end user. This enables user-level access control and governance.
    # 
    # API Scopes Explained:
    # - serving.serving-endpoints: Call Model Serving endpoints
    # - vectorsearch.vector-search-endpoints: Access Vector Search endpoints
    # - vectorsearch.vector-search-indexes: Query Vector Search indexes
    # - dashboards.genie: Access Genie spaces directly
    # - sql.warehouses: Access SQL warehouses
    # - sql.statement-execution: Execute SQL statements
    # - mcp.genie: Access Genie via MCP protocol
    # - mcp.functions: Access UC functions via MCP protocol
    # - mcp.vectorsearch: Access Vector Search via MCP protocol
    # - mcp.sql: Access SQL via MCP protocol
    userAuthPolicy = UserAuthPolicy(api_scopes=[
        "serving.serving-endpoints",
        "vectorsearch.vector-search-endpoints",
        "vectorsearch.vector-search-indexes",
        "dashboards.genie",
        "sql.warehouses",
        "sql.statement-execution",
        "mcp.genie",
        "mcp.functions",
        "mcp.vectorsearch",
        "mcp.sql"
    ])

    # ========================================================================
    # MODEL SIGNATURE EXAMPLE
    # ========================================================================
    # Create an example input to define the model's input/output schema
    # This helps MLflow understand the expected format and validate requests
    
    input_example = {
        "input": [{"role": "user", "content": "hi"}],  # Conversation messages
        "custom_inputs": {"thread_id": str(uuid.uuid4())}  # State management
    }
    
    # Print deployment progress banner
    print("\n" * 3)
    print("#" * 100)
    print("✅ Logging model to MLflow")
    print("#" * 100)
    print("\n" * 3)

    # ========================================================================
    # MLFLOW MODEL LOGGING
    # ========================================================================
    # Package the agent code with dependencies and log to MLflow
    # This creates a reproducible model artifact that can be deployed
    
    with mlflow.start_run():
        # Optional: Log metrics for model evaluation
        # mlflow.log_metrics({"accuracy": accuracy})
        
        logged_agent_info = mlflow.pyfunc.log_model(
            # ----------------------------------------------------------------
            # Model Identification
            # ----------------------------------------------------------------
            name="agent",  # Name used to reference this model in the run
            
            # ----------------------------------------------------------------
            # Model Code
            # ----------------------------------------------------------------
            python_model=agent_code,  # Path to agent.py file
            
            # ----------------------------------------------------------------
            # Model Schema
            # ----------------------------------------------------------------
            input_example=input_example,  # Defines input/output schema
            
            # ----------------------------------------------------------------
            # Dependency Management
            # ----------------------------------------------------------------
            # Pin exact versions of all dependencies for reproducibility
            # This ensures the deployed model uses the same versions as development
            pip_requirements=[
                # Databricks connectivity
                f"databricks-connect=={get_distribution('databricks-connect').version}",
                
                # MLflow for model serving
                f"mlflow=={get_distribution('mlflow').version}",
                
                # LangChain core framework
                f"langchain=={get_distribution('langchain').version}",
                
                # Databricks LangChain integration with memory support
                f"databricks-langchain[memory]=={get_distribution('databricks-langchain[memory]').version}",
                
                # MCP (Model Context Protocol) tool support
                "databricks-mcp",
                
                # Databricks AI Bridge for OBO authentication
                "databricks-ai-bridge",
            ],
            
            # ----------------------------------------------------------------
            # Code Packaging
            # ----------------------------------------------------------------
            # Include additional code directories needed by the agent
            code_paths=["utilities", "configs"],
            
            # ----------------------------------------------------------------
            # Artifacts
            # ----------------------------------------------------------------
            # Include configuration files as artifacts
            # These are accessible to the agent at runtime
            artifacts={"config_yaml": "./configs/config.yaml"},
            
            # ----------------------------------------------------------------
            # Authentication Policy
            # ----------------------------------------------------------------
            # Combine system and user authentication policies
            # This enables both resource access and OBO operations
            auth_policy=AuthPolicy(
                system_auth_policy=systemAuthPolicy,
                user_auth_policy=userAuthPolicy
            )
        )
    
    # Print logging success banner
    print("\n" * 3)
    print("#" * 100)
    print(f"✅ Model Successfully logged to MLflow with model uri - {logged_agent_info.model_uri}.")
    print("Performing Pre deployment Model Checks")
    print("#" * 100)
    print("\n" * 3)

    # ========================================================================
    # PRE-DEPLOYMENT VALIDATION
    # ========================================================================
    # Test the model locally before deploying to catch issues early
    # This validates that the model can load and make predictions
    
    mlflow.models.predict(
        # Reference the model by its run ID
        model_uri=f"runs:/{logged_agent_info.run_id}/agent",
        
        # Test with a simple input
        input_data={
            "input": [{"role": "user", "content": "hi"}],
            "custom_inputs": {"thread_id": "1"}
        },
        
        # Use uv for fast environment management
        env_manager="uv",
    )
    
    # Print validation success banner
    print("\n" * 3)
    print("#" * 100)
    print("✅ Model pre deployment checks passed. Registering model to Unity Catalog")
    print("#" * 100)
    print("\n" * 3)

    # ========================================================================
    # UNITY CATALOG REGISTRATION
    # ========================================================================
    # Register the model in Unity Catalog for governance and versioning
    
    # Configure MLflow to use Unity Catalog as the model registry
    mlflow.set_registry_uri("databricks-uc")

    # Extract Unity Catalog location from configuration
    catalog = config_loaded['LOGGING']['CATALOG_NAME']
    schema = config_loaded['LOGGING']['SCHEMA_NAME']
    model_name = config_loaded['LOGGING']['MODEL_NAME']
    endpoint_name = config_loaded['LOGGING']['ENDPOINT_NAME']

    # Construct fully qualified model name: catalog.schema.model_name
    UC_MODEL_NAME = f"{catalog}.{schema}.{model_name}"

    # Register the model in Unity Catalog
    # This creates a new version if the model already exists
    uc_registered_model_info = mlflow.register_model(
        model_uri=logged_agent_info.model_uri,
        name=UC_MODEL_NAME
    )
    
    # Print registration success banner
    print("\n" * 3)
    print("#" * 100)
    print(f"✅ Model successfully registered to Unity Catalog with model name - {UC_MODEL_NAME}")
    print(f"   Version: {uc_registered_model_info.version}")
    print("   Deploying model to Databricks Endpoint")
    print("#" * 100)
    print("\n" * 3)

    # ========================================================================
    # MODEL SERVING ENDPOINT DEPLOYMENT
    # ========================================================================
    # Deploy the registered model to a Model Serving endpoint
    # This makes the agent accessible via REST API
    
    deployment = deploy(
        # ----------------------------------------------------------------
        # Model Identification
        # ----------------------------------------------------------------
        model_name=UC_MODEL_NAME,  # Fully qualified UC model name
        model_version=uc_registered_model_info.version,  # Specific version
        
        # ----------------------------------------------------------------
        # Deployment Configuration
        # ----------------------------------------------------------------
        deploy_feedback_model=False,  # Don't deploy feedback collection model
        scale_to_zero=True,           # Enable auto-scaling to zero for cost savings
        endpoint_name=endpoint_name,  # Name of the serving endpoint
        
        # ----------------------------------------------------------------
        # Environment Variables
        # ----------------------------------------------------------------
        # Pass environment variables to the serving container
        # These are accessible via os.environ in the agent code
        environment_vars=env_configs
    )
    
    # Return the deployment object for further inspection
    # Contains endpoint URL, status, and configuration
    return deployment
