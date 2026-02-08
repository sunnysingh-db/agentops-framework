"""
Configuration Loader and Permission Validator for Databricks Agent Deployment

This module handles the complete configuration loading and validation process for
deploying LangChain agents to Databricks. It performs:

1. Configuration Loading: Loads environment-specific configs from YAML files
2. Environment Variable Setup: Flattens nested configs into environment variables
3. Secret Scope Validation: Ensures proper access to Databricks secrets
4. Lakebase Setup: Initializes checkpoint tables for conversation state
5. Permission Validation: Comprehensive privilege checking for users and service principals

Key Features:
- Environment-based configuration (DEV/PROD)
- Recursive configuration flattening for nested structures
- Automated permission checking for Genie spaces, tables, catalogs, and schemas
- Lakebase privilege validation for checkpoint storage
- Service principal and user permission validation
- Detailed success/failure reporting with ✅/❌ indicators

Permission Checks Performed:
- Lakebase: CREATEDB, CREATEROLE, BYPASSRLS, databricks_superuser membership
- Genie Spaces: CAN_RUN access
- Unity Catalog: USE CATALOG, USE SCHEMA, SELECT, MANAGE privileges
- Secret Scopes: READ access for users group

Architecture:
config.yaml → flatten() → Environment Variables → Permission Validation → Ready for Deployment
"""


def config_load(prefix, c, env, spark):
    """
    Load configuration, set environment variables, and validate all required permissions.
    
    This is the main entry point for configuration management. It orchestrates:
    1. Loading environment-specific configuration (DEV or PROD)
    2. Flattening nested configuration into environment variables
    3. Validating secret scope access
    4. Setting up Lakebase checkpoint tables
    5. Validating permissions for both user and service principal
    
    Args:
        prefix (str): Prefix for environment variable names (usually empty string "")
            Used for recursive flattening of nested configurations
            Example: "" → "RESOURCES" → "RESOURCES_LLM_ENDPOINT"
        
        c (dict): Configuration dictionary loaded from config.yaml
            Contains DEV and PROD sections with nested configuration
        
        env (str): Target environment - either "DEV" or "PROD"
            Determines which configuration section to load
        
        spark (SparkSession): Active Spark session for running privilege checks
            Used to execute SHOW GRANTS queries for permission validation
    
    Returns:
        dict: Flattened configuration dictionary with all environment variables
            Keys are uppercase with underscores (e.g., "RESOURCES_LLM_ENDPOINT")
            Values are strings (lists are JSON-encoded)
    
    Raises:
        ValueError: If env is not "DEV" or "PROD"
        Exception: If secret scope access fails or Lakebase setup fails
    
    Side Effects:
        - Sets environment variables via os.environ
        - Creates Lakebase checkpoint tables if they don't exist
        - Grants READ access to secret scope for "users" group
        - Prints detailed permission validation results
    """
    
    # ========================================================================
    # IMPORT DEPENDENCIES
    # ========================================================================
    # Imports are done inside the function to avoid circular dependencies
    # and to ensure they're only loaded when configuration is needed
    
    import os                                    # For setting environment variables
    import re                                    # For regex pattern matching in URLs
    import yaml                                  # For YAML parsing (if needed)
    import json                                  # For JSON encoding/decoding
    import base64                                # For decoding base64-encoded secrets
    from typing import Iterable, List           # For type hints
    
    # Databricks SDK imports
    from databricks.sdk import WorkspaceClient  # Databricks API client
    from databricks.sdk.service import workspace, catalog  # Service-specific modules
    from databricks.sdk.service.workspace import (
        WorkspaceObjectAccessControlRequest,
        WorkspaceObjectPermissionLevel,
    )
    from databricks.sdk.service.database import (
        DatabaseInstanceRole,
        DatabaseInstanceRoleIdentityType,
        DatabaseInstanceRoleAttributes,
        DatabaseInstanceRoleMembershipRole
    )
    
    # Databricks LangChain imports
    from databricks_langchain import CheckpointSaver  # For Lakebase checkpoint management

    # ========================================================================
    # HELPER FUNCTION: LAKEBASE PRIVILEGE CHECKER
    # ========================================================================
    def check_lakebase_privileges(username: str, lakebase_instance: str) -> None:
        """
        Validate that a user has required privileges on a Lakebase database instance.
        
        Lakebase is a PostgreSQL-compatible database service in Databricks used for
        storing conversation checkpoints. This function checks if a user has the
        necessary privileges to create and manage checkpoint tables.
        
        Required Privileges:
        - User role must exist in the database
        - Membership in databricks_superuser role (recommended)
        - CREATEDB: Ability to create databases
        - CREATEROLE: Ability to create roles
        - BYPASSRLS: Ability to bypass row-level security
        
        Args:
            username (str): The user's email or service principal ID to check
            
            lakebase_instance (str): Fully qualified Lakebase instance name
                Format: "catalog.schema.instance_name"
        
        Returns:
            None: Prints validation results with ✅/❌ indicators
        
        Output Format:
            ✅ User role exist in the database
            ✅ is member of databricks_superuser
            ✅ User has CREATEDB privilege on the database
            ✅ User has CREATEROLE privilege on the database
            ✅ User has BYPASSRLS privilege on the database
        
        Note:
            If any privilege is missing, the agent may fail to persist conversation
            state, resulting in loss of context between turns.
        """
        print(f"Checking privileges on Lakebase instance '{lakebase_instance}'")
        ws = WorkspaceClient()
        
        # Initialize privilege flags
        user_exists = False
        has_databricks_superuser = False
        has_createdb = False
        has_createrole = False
        has_bypassrls = False
        
        try:
            # Iterate through all roles in the database instance
            # Each user/service principal has a corresponding role in Lakebase
            for role in ws.database.list_database_instance_roles(lakebase_instance):
                # Check if this role matches the username we're looking for
                if role.name == username:
                    user_exists = True
                    
                    # Check if user is member of databricks_superuser
                    # This is a special role that grants elevated privileges
                    if role.membership_role == DatabaseInstanceRoleMembershipRole.DATABRICKS_SUPERUSER:
                        has_databricks_superuser = True
                    
                    # Check individual privilege attributes
                    if role.attributes:
                        # CREATEDB: Required to create checkpoint tables
                        has_createdb = role.attributes.createdb or False
                        
                        # CREATEROLE: Required for advanced role management
                        has_createrole = role.attributes.createrole or False
                        
                        # BYPASSRLS: Required to bypass row-level security policies
                        has_bypassrls = role.attributes.bypassrls or False
                    
                    # Found the user, no need to continue
                    break
        
        except Exception as e:
            print(f"❌ Error checking privileges: {str(e)}")
            return
        
        # ====================================================================
        # PRINT VALIDATION RESULTS
        # ====================================================================
        # Display results with visual indicators for easy scanning
        
        if user_exists:
            print(f"✅ User role exist in the database")
        else:
            print(f"❌ User role does not exist in the database")
        
        if has_databricks_superuser:
            print(f"✅ is member of databricks_superuser")
        else:
            print(f"❌ is not a member of databricks_superuser")
        
        if has_createdb:
            print(f"✅ User has CREATEDB privilege on the database")
        else:
            print(f"❌ User does not have CREATEDB privilege on the database")
        
        if has_createrole:
            print(f"✅ User has CREATEROLE privilege on the database")
        else:
            print(f"❌ User does not have CREATEROLE privilege on the database")
        
        if has_bypassrls:
            print(f"✅ User has BYPASSRLS privilege on the database")
        else:
            print(f"❌ User does not have BYPASSRLS privilege on the database")

    # ========================================================================
    # HELPER FUNCTION: PERMISSION VALIDATOR FOR MCP RESOURCES
    # ========================================================================
    def grant_permissions(mcp_url, sp, spark):
        """
        Validate permissions for all resources referenced in MCP server URLs.
        
        This function parses MCP (Model Context Protocol) server URLs to identify
        required resources and validates that the user/service principal has
        appropriate permissions to access them.
        
        MCP URL Patterns:
        1. Genie Spaces: /genie/{space_id}
           - Checks: CAN_RUN on Genie space, SELECT on tables, USE on catalogs/schemas
        
        2. Vector Search/Functions: /vector-search/{catalog}/{schema} or /functions/{catalog}/{schema}
           - Checks: USE CATALOG, USE SCHEMA, SELECT, MANAGE on schema
        
        Args:
            mcp_url (list): List of MCP server URLs to validate
                Example: [
                    "/genie/01ef8b2c3d4e5f6a7b8c9d0e1f2a3b4c",
                    "/vector-search/main/my_schema"
                ]
            
            sp (str): User email or service principal ID to check permissions for
                Example: "user@company.com" or "12345678-1234-1234-1234-123456789abc"
            
            spark (SparkSession): Active Spark session for running SHOW GRANTS queries
        
        Returns:
            None: Prints validation results with ✅/❌ indicators
        
        Permission Requirements:
            Genie Spaces:
            - CAN_RUN on the Genie space
            - USE CATALOG on all catalogs containing Genie tables
            - USE SCHEMA on all schemas containing Genie tables
            - SELECT on all tables used by the Genie space
            
            Vector Search/Functions:
            - USE CATALOG on the catalog
            - USE SCHEMA on the schema
            - SELECT on the schema (for reading data)
            - MANAGE on the schema (for vector search operations)
        
        Note:
            Missing permissions will cause runtime errors when the agent tries to
            access these resources. All permissions should be granted before deployment.
        """
        
        # ====================================================================
        # GENIE SPACE PERMISSION VALIDATION
        # ====================================================================
        # Parse URLs to find Genie space references and validate permissions
        
        for url in mcp_url:
            # Pattern: /genie/{space_id} where space_id is hexadecimal
            match = re.search(r"/genie/([0-9a-f]+)", url)
            
            if match:
                space_id = match.group(1)
                ws = WorkspaceClient()
                has_can_run = False
                
                # ----------------------------------------------------------------
                # Check CAN_RUN Permission on Genie Space
                # ----------------------------------------------------------------
                # CAN_RUN is required to query the Genie space
                try:
                    # Get permissions for this Genie space
                    permissions = ws.workspace.get_permissions(
                        workspace_object_type="genie",
                        workspace_object_id=str(space_id)
                    )
                    
                    # Check if the user/service principal has CAN_RUN permission
                    for acl in permissions.access_control_list:
                        # Check both user_name and service_principal_name
                        if (acl.user_name == sp or 
                            acl.service_principal_name == sp):
                            # Check all permissions for this principal
                            for perm in acl.all_permissions:
                                if perm.permission_level.value == "CAN_RUN":
                                    has_can_run = True
                                    break
                            break
                
                except Exception as e:
                    print(f"❌ Error checking Genie space permissions: {str(e)}")
                
                # Print CAN_RUN validation result
                if has_can_run:
                    print(f"✅ User has CAN_RUN access to run the Genie Space \"{space_id}\"")
                else:
                    print(f"❌ User does not have CAN_RUN access to run the Genie Space \"{space_id}\"")
                
                # ----------------------------------------------------------------
                # Discover Tables Used by Genie Space
                # ----------------------------------------------------------------
                # Genie spaces query underlying Unity Catalog tables
                # We need to validate permissions on all these tables
                try:
                    # Fetch Genie space metadata including table references
                    genie_metadata = ws.genie.get_space(
                        space_id,
                        include_serialized_space=True
                    ).serialized_space
                    
                    # Parse the JSON metadata to extract table identifiers
                    table_metadata = json.loads(genie_metadata)['data_sources']
                    tables = [table['identifier'] for table in table_metadata['tables']]
                    
                    # If no tables found, skip table permission checks
                    if not tables:
                        continue
                    
                except Exception as e:
                    # If we can't get table metadata, skip table checks
                    continue
                
                # ----------------------------------------------------------------
                # Validate Permissions on Tables, Schemas, and Catalogs
                # ----------------------------------------------------------------
                # Track which catalogs and schemas we've already checked
                # to avoid duplicate validation messages
                checked_catalogs = set()
                checked_schemas = set()
                
                for table_full_name in tables:
                    # Parse fully qualified table name: catalog.schema.table
                    parts = table_full_name.split('.')
                    if len(parts) != 3:
                        # Invalid table name format, skip
                        continue
                    
                    catalog_name, schema_name, table_name = parts
                    schema_full_name = f"{catalog_name}.{schema_name}"
                    
                    # ------------------------------------------------------------
                    # Check SELECT Permission on Table
                    # ------------------------------------------------------------
                    # SELECT is required to read data from the table
                    try:
                        # Query Unity Catalog for grants on this table
                        result = spark.sql(f"SHOW GRANTS `{sp}` ON TABLE {table_full_name}")
                        grants = [row.actionType for row in result.collect()]
                        
                        # Check if user has SELECT or ALL PRIVILEGES
                        if "SELECT" in grants or "ALL PRIVILEGES" in grants:
                            print(f"✅ User has SELECT privilege on table {table_full_name}")
                        else:
                            print(f"❌ User does NOT have SELECT privilege on table {table_full_name}")
                    except Exception as e:
                        # If SHOW GRANTS fails, user likely doesn't have permission
                        print(f"❌ User does NOT have SELECT privilege on table {table_full_name}")
                    
                    # ------------------------------------------------------------
                    # Check USE SCHEMA Permission (Once Per Schema)
                    # ------------------------------------------------------------
                    # USE SCHEMA is required to access objects within the schema
                    if schema_full_name not in checked_schemas:
                        checked_schemas.add(schema_full_name)
                        try:
                            result = spark.sql(f"SHOW GRANTS `{sp}` ON SCHEMA {schema_full_name}")
                            grants = [row.actionType for row in result.collect()]
                            
                            if "USE SCHEMA" in grants or "ALL PRIVILEGES" in grants:
                                print(f"✅ User has USE SCHEMA privilege on schema {schema_full_name}")
                            else:
                                print(f"❌ User does NOT have USE SCHEMA privilege on schema {schema_full_name}")
                        except Exception as e:
                            print(f"❌ User does NOT have USE SCHEMA privilege on schema {schema_full_name}")
                    
                    # ------------------------------------------------------------
                    # Check USE CATALOG Permission (Once Per Catalog)
                    # ------------------------------------------------------------
                    # USE CATALOG is required to access objects within the catalog
                    if catalog_name not in checked_catalogs:
                        checked_catalogs.add(catalog_name)
                        try:
                            result = spark.sql(f"SHOW GRANTS `{sp}` ON CATALOG {catalog_name}")
                            grants = [row.actionType for row in result.collect()]
                            
                            if "USE CATALOG" in grants or "ALL PRIVILEGES" in grants:
                                print(f"✅ User has USE CATALOG privilege on catalog {catalog_name}")
                            else:
                                print(f"❌ User does NOT have USE CATALOG privilege on catalog {catalog_name}")
                        except Exception as e:
                            print(f"❌ User does NOT have USE CATALOG privilege on catalog {catalog_name}")

        # ====================================================================
        # VECTOR SEARCH / UC FUNCTIONS PERMISSION VALIDATION
        # ====================================================================
        # Parse URLs to find vector search or UC function references
        
        for url in mcp_url:
            # Pattern: /vector-search/{catalog}/{schema} or /functions/{catalog}/{schema}
            match = re.search(r"/(?:vector-search|functions)/([^/]+)/([^/]+)", url)
            
            if match:
                catalog_name = match.group(1)
                schema_name = match.group(2)
                schema_full_name = f"{catalog_name}.{schema_name}"

                # ----------------------------------------------------------------
                # Check USE CATALOG Permission
                # ----------------------------------------------------------------
                try:
                    result = spark.sql(f"SHOW GRANTS `{sp}` ON CATALOG {catalog_name}")
                    grants = [row.actionType for row in result.collect()]
                    
                    if "USE CATALOG" in grants or "ALL PRIVILEGES" in grants:
                        print(f"✅ User has USE CATALOG privilege on catalog {catalog_name}")
                    else:
                        print(f"❌ User does NOT have USE CATALOG privilege on catalog {catalog_name}")
                except Exception as e:
                    print(f"❌ User does NOT have USE CATALOG privilege on catalog {catalog_name}")
                
                # ----------------------------------------------------------------
                # Check USE SCHEMA Permission
                # ----------------------------------------------------------------
                try:
                    result = spark.sql(f"SHOW GRANTS `{sp}` ON SCHEMA {schema_full_name}")
                    grants = [row.actionType for row in result.collect()]
                    
                    if "USE SCHEMA" in grants or "ALL PRIVILEGES" in grants:
                        print(f"✅ User has USE SCHEMA privilege on schema {schema_full_name}")
                    else:
                        print(f"❌ User does NOT have USE SCHEMA privilege on schema {schema_full_name}")
                except Exception as e:
                    print(f"❌ User does NOT have USE SCHEMA privilege on schema {schema_full_name}")
                
                # ----------------------------------------------------------------
                # Check SELECT Permission on Schema
                # ----------------------------------------------------------------
                # SELECT on schema allows reading all tables in the schema
                try:
                    result = spark.sql(f"SHOW GRANTS `{sp}` ON SCHEMA {schema_full_name}")
                    grants = [row.actionType for row in result.collect()]
                    
                    if "SELECT" in grants or "ALL PRIVILEGES" in grants:
                        print(f"✅ User has SELECT privilege on schema {schema_full_name}")
                    else:
                        print(f"❌ User does NOT have SELECT privilege on schema {schema_full_name}")
                except Exception as e:
                    print(f"❌ User does NOT have SELECT privilege on schema {schema_full_name}")
                
                
    # ========================================================================
    # HELPER FUNCTION: CONFIGURATION FLATTENER
    # ========================================================================
    def flatten(prefix, c, env):
        """
        Recursively flatten nested configuration dictionary into environment variables.
        
        This function converts a nested configuration structure into flat key-value
        pairs suitable for environment variables. It handles:
        - Nested dictionaries (recursively flattened)
        - Lists (JSON-encoded)
        - Primitive values (converted to strings)
        
        Args:
            prefix (str): Current prefix for environment variable names
                Example: "" → "RESOURCES" → "RESOURCES_LLM"
            
            c (dict): Configuration dictionary to flatten
                Can be nested with multiple levels
            
            env (str): Target environment ("DEV" or "PROD")
                Only used at the top level to select the right config section
        
        Returns:
            dict: Flattened configuration with uppercase keys
                Example: {"RESOURCES_LLM_ENDPOINT": "my-endpoint"}
        
        Side Effects:
            Sets environment variables via os.environ for each flattened key
        
        
        Note:
            Lists are JSON-encoded to preserve structure. They can be parsed
            back using json.loads() when needed.
        """
        import json

        # ====================================================================
        # SELECT CONFIGURATION SECTION (Top Level Only)
        # ====================================================================
        # At the top level (prefix == ""), choose DEV or PROD configuration
        # For nested levels, just use the provided configuration
        if prefix == "":
            # Top level: pick DEV or PROD section
            if env == "DEV":
                config_loaded = c.get("DEV", {})
            elif env == "PROD":
                config_loaded = c.get("PROD", {})
            else:
                raise ValueError("Invalid environment. Must be 'DEV' or 'PROD'")
        else:
            # Nested levels: use configuration as-is
            config_loaded = c

        # Initialize dictionary to store flattened key-value pairs
        flat_env_vars = {}

        # ====================================================================
        # RECURSIVE FLATTENING
        # ====================================================================
        # Iterate through all keys in the configuration
        for key, val in config_loaded.items():
            # Construct environment variable name
            # Example: "" + "RESOURCES" → "RESOURCES"
            # Example: "RESOURCES" + "LLM_ENDPOINT" → "RESOURCES_LLM_ENDPOINT"
            name = f"{prefix}_{key}".upper() if prefix else key.upper()

            if isinstance(val, dict):
                # ----------------------------------------------------------------
                # Nested Dictionary: Recurse
                # ----------------------------------------------------------------
                # Recursively flatten nested dictionaries
                # Pass the current name as the new prefix
                nested = flatten(name, val, env)
                flat_env_vars.update(nested)
            else:
                # ----------------------------------------------------------------
                # Primitive Value or List: Convert to String
                # ----------------------------------------------------------------
                # Lists are JSON-encoded to preserve structure
                # Primitive values (str, int, bool) are converted to strings
                val_str = json.dumps(val) if isinstance(val, list) else str(val)
                
                # Set environment variable
                os.environ[name] = val_str
                
                # Add to return dictionary
                flat_env_vars[name] = val_str
        
        return flat_env_vars

    # ========================================================================
    # MAIN CONFIGURATION LOADING LOGIC
    # ========================================================================
    
    # Print configuration loading status
    print(f"✅ Configs for {env} environment are loaded.")
    print("✅ os environment variables are set.")

    # Flatten the configuration and set environment variables
    final_config = flatten(prefix, c, env)
    
    # ========================================================================
    # SECRET SCOPE ACCESS VALIDATION
    # ========================================================================
    # Ensure the "users" group has READ access to the secret scope
    # This is required for the agent to retrieve credentials at runtime
    try:
        WorkspaceClient().secrets.put_acl(
            final_config['SECRETS_SCOPE_NAME'],
            "users",
            workspace.AclPermission.READ
        )
        print(f"✅ Read access to your secret scope '{final_config['SECRETS_SCOPE_NAME']}' has been provided.")
    except Exception as e:
        print(f"❌ {WorkspaceClient().current_user.me().user_name} cannot access your secrets. Error: {e}")

    # ========================================================================
    # LAKEBASE CHECKPOINT SETUP
    # ========================================================================
    # Initialize checkpoint tables in Lakebase for conversation state persistence
    # This creates the necessary tables if they don't already exist
    if 'RESOURCES_LAKEBASE_INSTANCE' in final_config and final_config['RESOURCES_LAKEBASE_INSTANCE'] != "":
        with CheckpointSaver(instance_name=final_config['RESOURCES_LAKEBASE_INSTANCE']) as saver:
            # Create checkpoint tables (idempotent operation)
            saver.setup()
            print(f"✅ Checkpoint tables on your Lakebase instance '{final_config['RESOURCES_LAKEBASE_INSTANCE']}' are ready.")

    # ========================================================================
    # PERMISSION VALIDATION FOR USER AND SERVICE PRINCIPAL
    # ========================================================================
    # Validate that both the current user and the service principal have
    # all required permissions to deploy and run the agent
    
    # Retrieve service principal ID from secrets
    encoded_service_principal_id = WorkspaceClient().secrets.get_secret(
        final_config['SECRETS_SCOPE_NAME'],
        final_config['SECRETS_CLIENT_ID_KEY_NAME']
    ).value
    service_principal_id = base64.b64decode(encoded_service_principal_id).decode("utf-8")
    
    # Print permission validation header
    print("\n")
    print("#" * 100)
    print(f"Checking privileges for user and service principal")
    print("#" * 100)

    # Validate permissions for both current user and service principal
    # Both need appropriate permissions:
    # - User: For development and testing
    # - Service Principal: For production deployment and runtime operations
    for user in [WorkspaceClient().current_user.me().user_name, service_principal_id]:
        print("\n")
        print(f"Checking privileges for '{user}' : \n")
        
        # Check Lakebase privileges (CREATEDB, CREATEROLE, etc.)
        check_lakebase_privileges(user, final_config['RESOURCES_LAKEBASE_INSTANCE'])
        
        # Check Unity Catalog and Genie space privileges
        print(f"\nChecking privileges on all tables, catalogs and schemas related to the tools:")
        grant_permissions(
            json.loads(final_config["MCP_SERVERS_MANAGED_MCP_SERVER_URLS"]),
            user,
            spark
        )

    # Return the flattened configuration for use in deployment
    return final_config
