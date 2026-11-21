"""Configuration and path resolution utilities for PCA_YTM."""

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the root directory of the PCA_YTM repository."""
    return Path(__file__).resolve().parents[3]


def load_config(name: str = "data.yaml") -> dict[str, Any]:
    """Load a YAML configuration file from the repository's configs directory."""
    config_path = get_project_root() / "configs" / name
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
