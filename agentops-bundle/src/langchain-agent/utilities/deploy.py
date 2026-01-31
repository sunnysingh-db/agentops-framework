

def deploy_model(config,agent_code,env_configs,env):
  import mlflow
  from databricks_langchain import UnityCatalogTool, VectorSearchRetrieverTool
  from mlflow.models.resources import DatabricksTable,DatabricksServingEndpoint,DatabricksLakebase
  from pkg_resources import get_distribution
  from databricks.agents import deploy
  from databricks.sdk import WorkspaceClient
  import json
  import uuid

  if env == "DEV":
      config_loaded = config.get("DEV", {})
  elif env == "PROD":
      config_loaded = config.get("PROD", {})
  else:
      raise ValueError("Invalid environment")

  


  resources = []
  if config_loaded['RESOURCES']['GENIE_SPACES']:
    for space in config_loaded['RESOURCES']['GENIE_SPACES']:
      genie_metadata = WorkspaceClient().genie.get_space(space,include_serialized_space=True).serialized_space
      table_metadata = json.loads(genie_metadata)['data_sources']
      tables = [table['identifier'] for table in table_metadata['tables']]

  for table in tables:
    resources.append(DatabricksTable(table))

  resources.append(DatabricksServingEndpoint(config_loaded['RESOURCES']['LLM_ENDPOINT']))
  resources.append(DatabricksLakebase(database_instance_name=config_loaded['RESOURCES']['LAKEBASE_INSTANCE']))


  # Example input for model signature and validation
  input_example = {"input": [{"role": "user", "content": "hi"}] ,  "custom_inputs": {"thread_id": str(uuid.uuid4())}}
  print("/n"*3)
  print("#"*100)
  print("Logging model to MLflow")
  print("#"*100)
  print("/n"*3)

  # Log the agent model to MLflow with specified resources and pip requirements
  with mlflow.start_run():
      #mlflow.log_metrics({"accuracy": accuracy})
      logged_agent_info = mlflow.pyfunc.log_model(
          name="agent",  # Registered model name
          python_model=agent_code,  # Python model file
          input_example=input_example,  # Example input for schema
          resources=resources,  # Databricks resources for deployment
          pip_requirements=[
                f"databricks-connect=={get_distribution('databricks-connect').version}",  # Pin databricks-connect
                f"mlflow=={get_distribution('mlflow').version}",  # Pin mlflow
              #   f"langgraph=={get_distribution('langgraph').version}",  # Core LangGraph
                f"langchain=={get_distribution('langchain').version}",  # Core LangChain support (not just databricks integration)
              #   "langchain-community",  # Optional but recommended for additional memory helpers and integrations
              #   "psycopg[binary]==3.2.1",  # Required for Postgres/Lakebase based checkpoint stores
                f"databricks-langchain[memory]=={get_distribution('databricks-langchain[memory]').version}",  # Databricks LangChain integration with memory support
                "databricks-mcp",  # For MCP tool client support
                "databricks-ai-bridge",  # Required for Databricks AI integrations
            ],
          code_paths=["utilities", "configs"],
          artifacts={"config_yaml": "./configs/config.yaml"}
      )
  print("/n"*3)
  print("#"*100)
  print(f"Model Successfully logged to MLflow with model uri - {logged_agent_info.model_uri}. \n Performing Pre deployment Model Checks")
  print("#"*100)
  print("/n"*3)


  mlflow.models.predict(
      model_uri=f"runs:/{logged_agent_info.run_id}/agent",
      input_data={"input": [{"role": "user", "content": "hi"}], "custom_inputs": {"thread_id": "1"}},
      env_manager="uv",
  )
  print("/n"*3)
  print("#"*100)
  print("Model pre deployment checks passed. Registering model to Unity Catalog")
  print("#"*100)
  print("/n"*3)


  # Set MLflow registry URI to Databricks Unity Catalog
  mlflow.set_registry_uri("databricks-uc")


  # Define Unity Catalog location for the model
  catalog = config_loaded['LOGGING']['CATALOG_NAME']
  schema = config_loaded['LOGGING']['SCHEMA_NAME']
  model_name = config_loaded['LOGGING']['MODEL_NAME']
  endpoint_name = config_loaded['LOGGING']['ENDPOINT_NAME']

  UC_MODEL_NAME = f"{catalog}.{schema}.{model_name}"

  # Register the logged agent model to Unity Catalog
  uc_registered_model_info = mlflow.register_model(
      model_uri=logged_agent_info.model_uri, name=UC_MODEL_NAME
  )
  print("/n"*3)
  print("#"*100)
  print(f"Model successfully registered to Unity Catalog with model name - {UC_MODEL_NAME} and version - {uc_registered_model_info.version}. \n Deploying model to Databricks Endpoint")
  print("#"*100)
  print("/n"*3)


  # Deploy the registered MLflow model from Unity Catalog to a Databricks endpoint
  deployment = deploy(
      model_name=UC_MODEL_NAME,  # Fully qualified model name in Unity Catalog
      model_version=uc_registered_model_info.version,  # Specific model version to deploy
      deploy_feedback_model=False,
      scale_to_zero=True,
      endpoint_name=endpoint_name,
      environment_vars=env_configs
  )

