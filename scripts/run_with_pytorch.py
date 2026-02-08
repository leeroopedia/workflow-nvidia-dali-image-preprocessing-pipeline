#!/usr/bin/env python3
"""Run the DALI preprocessing pipeline integrated with PyTorch DataLoader.

Demonstrates how to use the DALI proxy server with a standard PyTorch
Dataset and DataLoader, enabling GPU-accelerated preprocessing within
a familiar PyTorch data loading workflow.

Usage:
    python scripts/run_with_pytorch.py --images_dir ./data/images
    python scripts/run_with_pytorch.py --images_dir ./data/images --batch_size 8 --num_workers 4
    python scripts/run_with_pytorch.py --help

Reference:
    NVIDIA DALI docs/examples/zoo/images/decode_and_transform_pytorch.py
"""

import argparse
import glob
import logging
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class ImageFileDataset(Dataset):
    """PyTorch dataset that loads encoded image files as byte arrays.

    Works with the DALI proxy server — the transform callback is set to
    dali_server.proxy, which sends encoded bytes through the DALI pipeline
    for GPU-accelerated decoding and transformation.

    Args:
        images_dir: Directory containing image files.
        transform: Optional callable applied to encoded image bytes.
    """

    IMAGE_EXTENSIONS = {"*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp"}

    def __init__(self, images_dir: str, transform=None) -> None:
        self.images_dir = images_dir
        self.transform = transform
        self.file_paths = sorted(
            p
            for ext in self.IMAGE_EXTENSIONS
            for p in glob.glob(ext, root_dir=images_dir)
        )
        if not self.file_paths:
            raise ValueError(f"No image files found in {images_dir}")
        logger.info("Dataset: %d images from %s", len(self.file_paths), images_dir)

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        file_path = Path(self.images_dir) / self.file_paths[idx]
        encoded_img = np.expand_dims(
            np.fromfile(file_path, dtype=np.uint8), axis=0
        )
        if self.transform is not None:
            return self.transform(encoded_img)
        return encoded_img


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        required=True,
        help="Directory containing image files",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for DataLoader (default: 4)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="Number of CPU workers for DataLoader (default: 2)",
    )
    parser.add_argument(
        "--num_threads",
        type=int,
        default=4,
        help="Number of CPU threads for DALI pipeline (default: 4)",
    )
    parser.add_argument(
        "--resize_height",
        type=int,
        default=224,
        help="Target image height (default: 224)",
    )
    parser.add_argument(
        "--resize_width",
        type=int,
        default=224,
        help="Target image width (default: 224)",
    )
    args = parser.parse_args()

    if not Path(args.images_dir).is_dir():
        logger.error("Images directory not found: %s", args.images_dir)
        sys.exit(1)

    import nvidia.dali.plugin.pytorch.experimental.proxy as dali_proxy
    from src.pipeline.image_pipeline import create_preprocess_pipeline

    # Build the DALI pipeline
    pipe = create_preprocess_pipeline(
        source_name="images",
        resize_height=args.resize_height,
        resize_width=args.resize_width,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        device_id=0,
    )

    logger.info("Starting DALI proxy server...")

    with dali_proxy.DALIServer(pipe) as dali_server:
        dataset = ImageFileDataset(
            args.images_dir,
            transform=dali_server.proxy,
        )

        dataloader = dali_proxy.DataLoader(
            dali_server,
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            drop_last=True,
        )

        logger.info("Iterating over dataset with PyTorch DataLoader...")
        for batch_idx, images in enumerate(dataloader):
            logger.info(
                "Batch %d: shape=%s, dtype=%s, device=%s",
                batch_idx,
                list(images.shape),
                images.dtype,
                images.device,
            )

    logger.info("Processing complete.")


if __name__ == "__main__":
    main()
