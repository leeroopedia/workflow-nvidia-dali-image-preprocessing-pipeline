"""Tests for data source utilities."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.data.sources import (
    load_image_bytes,
    load_images_from_directory,
    ExternalImageSource,
)


@pytest.fixture
def sample_images_dir(tmp_path):
    """Create a temporary directory with fake JPEG files."""
    for i in range(5):
        # Write minimal bytes (not valid JPEG, but sufficient for byte loading)
        (tmp_path / f"img_{i:03d}.jpg").write_bytes(b"\xff\xd8\xff" + bytes(100))
    return str(tmp_path)


def test_load_image_bytes(sample_images_dir):
    files = sorted(Path(sample_images_dir).glob("*.jpg"))
    data = load_image_bytes(str(files[0]))
    assert isinstance(data, np.ndarray)
    assert data.dtype == np.uint8
    assert len(data) == 103  # 3 header bytes + 100 body bytes


def test_load_image_bytes_missing_file():
    with pytest.raises(FileNotFoundError):
        load_image_bytes("/nonexistent/path/image.jpg")


def test_load_images_from_directory(sample_images_dir):
    files = load_images_from_directory(sample_images_dir)
    assert len(files) == 5
    assert all(f.endswith(".jpg") for f in files)


def test_load_images_from_directory_missing():
    with pytest.raises(FileNotFoundError):
        load_images_from_directory("/nonexistent/directory")


def test_external_image_source(sample_images_dir):
    files = load_images_from_directory(sample_images_dir)
    source = ExternalImageSource(files, batch_size=2)

    batches = list(source)
    assert len(batches) == 3  # 5 images, batch_size=2 -> 3 batches (2+2+1)
    assert len(batches[0]) == 2
    assert len(batches[2]) == 1  # last batch has 1 image


def test_external_image_source_empty():
    with pytest.raises(ValueError):
        ExternalImageSource([], batch_size=2)
