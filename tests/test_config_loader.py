"""Tests for configuration loader."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.config_loader import (
    load_config,
    get_pipeline_config,
    get_data_config,
    get_decode_config,
    get_transform_config,
    get_output_config,
)


@pytest.fixture
def sample_config(tmp_path):
    config = {
        "pipeline": {"batch_size": 8, "num_threads": 2, "device_id": 0},
        "data": {"source_type": "file_reader", "images_dir": "/data"},
        "decode": {"device": "mixed", "output_type": "RGB"},
        "transforms": {"resize": {"height": 256, "width": 256}},
        "output": {"mode": "direct"},
    }
    config_path = tmp_path / "test_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)
    return str(config_path)


def test_load_config(sample_config):
    config = load_config(sample_config)
    assert config["pipeline"]["batch_size"] == 8
    assert config["data"]["source_type"] == "file_reader"


def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/config.yaml")


def test_get_pipeline_config(sample_config):
    config = load_config(sample_config)
    pipe_cfg = get_pipeline_config(config)
    assert pipe_cfg["batch_size"] == 8
    assert pipe_cfg["num_threads"] == 2


def test_get_data_config(sample_config):
    config = load_config(sample_config)
    data_cfg = get_data_config(config)
    assert data_cfg["images_dir"] == "/data"


def test_get_decode_config(sample_config):
    config = load_config(sample_config)
    decode_cfg = get_decode_config(config)
    assert decode_cfg["device"] == "mixed"


def test_get_transform_config(sample_config):
    config = load_config(sample_config)
    transform_cfg = get_transform_config(config)
    assert transform_cfg["resize"]["height"] == 256


def test_get_output_config(sample_config):
    config = load_config(sample_config)
    output_cfg = get_output_config(config)
    assert output_cfg["mode"] == "direct"


def test_missing_sections():
    """Config with missing sections should return empty dicts."""
    config = {"pipeline": {"batch_size": 4}}
    assert get_data_config(config) == {}
    assert get_decode_config(config) == {}
    assert get_transform_config(config) == {}
    assert get_output_config(config) == {}
