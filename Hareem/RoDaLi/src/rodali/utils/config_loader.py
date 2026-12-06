
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_config():
    """Load and validate the central project configuration."""
    config_path = PROJECT_ROOT / "config" / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict) or not config:
        raise ValueError(
            "The configuration file is empty or has an invalid structure."
        )

    return config


def get_project_path(relative_path):
    """Resolve a project-relative path to an absolute path."""
    return PROJECT_ROOT / Path(relative_path)
