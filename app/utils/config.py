import yaml

def load_config():
    """Load YAML config."""
    with open("app/config.yml", "r") as f:
        return yaml.safe_load(f)

