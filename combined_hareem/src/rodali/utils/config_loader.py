from pathlib import Path

import yaml


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def get_project_path(relative_path):
    """
    Resolve a path relative to the project root.
    """

    return PROJECT_ROOT / relative_path


def load_config():
    """
    Load the project YAML configuration.
    """

    config_path = PROJECT_ROOT / "config" / "config.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config