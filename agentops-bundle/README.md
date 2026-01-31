%md
# Config driven AgentOps with MCP on Databricks

This is a config-driven agentops framework on Databricks to automate building and deployment of agents on Databricks.

### Prerequisites:
- A Service Principal with client id and client secret stored in secrets
- Lakebase instance access for short term memory
- Permissions on a catalog and schema to log and deploy agents
- MCP URLS for managed and custom mcp servers for UC Tools, Genie spaces, vector search index etc from MCP Servers tab under Agents tab on left pane

At a minimum, the service principal must be provided following permission:
- Can manage access to all the notebooks and files on this repository. 
- Edit access to the MLflow experiment of the current experiment. 
- All access on the catalogue and schema under which the agent will be registered. 
- Can manage access on all the Genie spaces , vector search indexes or UC Functions that would be used as a part of tools. 
- Appropriate permissions and roles on the lakebase instance. 

###  Kickstart:

 To use this framework, you can directly start with going to the config folder and updating the below [configs]($./configs). 

 - [config.yaml]($src/langchain-agent/configs/config.yaml) - update MCP Server Links, Catalog details for model logging, LLM endpoint, Lakebase instance name and secret details for Service principal credentials 
 - [system_prompt.py]($src/langchain-agent/configs/system_prompt.py) - A sample system prompt instruction has already been provided. Kindly modify the instruction based on the business requirement
 - [eval_data.py]($src/langchain-agent/configs/system_prompt.py) - update set of questions and their expected responses that you would want to evaluate your agent on before deployment


### Reference:
- Use [this](https://docs.databricks.com/aws/en/generative-ai/agent-framework/langchain-uc-integration) guide to create and register UC Functions that can be used by your agent
- Use [this](https://docs.databricks.com/aws/en/security/secrets/) guide to create secret scopes for your Service principal credentials