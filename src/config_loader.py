"""Configuration loader for DALI image preprocessing pipeline.

Reads YAML configuration files and provides typed access to pipeline settings.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded configuration from %s", config_path)
    return config


def get_pipeline_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract pipeline execution settings from the full config."""
    return config.get("pipeline", {})


def get_data_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract data source settings from the full config."""
    return config.get("data", {})


def get_decode_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract decode settings from the full config."""
    return config.get("decode", {})


def get_transform_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract transformation settings from the full config."""
    return config.get("transforms", {})


def get_output_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract output settings from the full config."""
    return config.get("output", {})
