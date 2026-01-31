

def flatten(prefix, c, env):
    import os
    import json

    # First choose the right config block only once:
    if prefix == "":
        # Top level: pick DEV or PROD
        if env == "DEV":
            config_loaded = c.get("DEV", {})
        elif env == "PROD":
            config_loaded = c.get("PROD", {})
        else:
            raise ValueError("Invalid environment")
    else:
        # Nested levels just go deeper
        config_loaded = c

    flat_env_vars = {}

    for key, val in config_loaded.items():
        name = f"{prefix}_{key}".upper() if prefix else key.upper()

        if isinstance(val, dict):
            # Recurse without re-selecting DEV again
            nested = flatten(name, val, env)
            flat_env_vars.update(nested)
        else:
            val_str = json.dumps(val) if isinstance(val, list) else str(val)
            os.environ[name] = val_str
            flat_env_vars[name] = val_str

    return flat_env_vars
