"""Data source utilities for loading and feeding images into DALI pipelines.

Provides helpers for reading image files from disk as numpy byte arrays,
and an iterator-based external source for batch feeding.

Reference:
    NVIDIA DALI docs/examples/zoo/images/decode.py (np.fromfile pattern)
"""

import logging
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def load_image_bytes(file_path: str) -> np.ndarray:
    """Read an image file into a numpy byte array.

    Args:
        file_path: Path to an encoded image file.

    Returns:
        1-D numpy array of dtype uint8 containing the raw file bytes.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    return np.fromfile(path, dtype=np.uint8)


def load_images_from_directory(
    images_dir: str,
    extensions: Optional[set] = None,
) -> List[str]:
    """Collect image file paths from a directory.

    Args:
        images_dir: Path to directory containing image files.
        extensions: Set of valid file extensions (with leading dot).
            Defaults to common image formats.

    Returns:
        Sorted list of absolute file paths.

    Raises:
        FileNotFoundError: If the directory does not exist.
    """
    exts = extensions or IMAGE_EXTENSIONS
    dir_path = Path(images_dir)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    files = sorted(
        str(p) for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )
    logger.info("Found %d image files in %s", len(files), images_dir)
    return files


class ExternalImageSource:
    """Batch iterator that yields encoded image byte arrays for fn.external_source.

    Reads image files from a list of paths in batches, wrapping around
    at the end of the file list.

    Args:
        file_paths: List of image file paths.
        batch_size: Number of images per batch.

    Example:
        >>> source = ExternalImageSource(file_paths, batch_size=4)
        >>> for batch in source:
        ...     # batch is a list of numpy arrays
        ...     pipe.run(encoded_images=batch)
    """

    def __init__(self, file_paths: List[str], batch_size: int) -> None:
        if not file_paths:
            raise ValueError("file_paths must be a non-empty list")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.file_paths = file_paths
        self.batch_size = batch_size
        self._index = 0

    def __iter__(self) -> "ExternalImageSource":
        self._index = 0
        return self

    def __next__(self) -> List[np.ndarray]:
        if self._index >= len(self.file_paths):
            raise StopIteration

        batch = []
        for _ in range(self.batch_size):
            idx = self._index % len(self.file_paths)
            batch.append(load_image_bytes(self.file_paths[idx]))
            self._index += 1
            if self._index >= len(self.file_paths):
                break

        return batch

    def __len__(self) -> int:
        return (len(self.file_paths) + self.batch_size - 1) // self.batch_size
