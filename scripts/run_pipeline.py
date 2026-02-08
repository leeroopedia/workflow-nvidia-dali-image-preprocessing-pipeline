#!/usr/bin/env python3
"""Run the DALI image preprocessing pipeline.

This is the main entry point for executing the GPU-accelerated image
preprocessing pipeline. It reads a configuration file, builds the DALI
pipeline, and processes images from a specified directory.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml --images_dir ./data/images
    python scripts/run_pipeline.py --images_dir ./data/images --resize_height 320 --resize_width 320
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="Directory containing images to process (overrides config)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Number of images per batch (overrides config)",
    )
    parser.add_argument(
        "--resize_height",
        type=int,
        default=None,
        help="Target image height after resize (overrides config)",
    )
    parser.add_argument(
        "--resize_width",
        type=int,
        default=None,
        help="Target image width after resize (overrides config)",
    )
    parser.add_argument(
        "--device_id",
        type=int,
        default=None,
        help="GPU device index (overrides config)",
    )
    parser.add_argument(
        "--num_threads",
        type=int,
        default=None,
        help="Number of CPU threads (overrides config)",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        default=False,
        help="Apply ImageNet normalization (crop_mirror_normalize)",
    )
    parser.add_argument(
        "--save_output",
        action="store_true",
        default=False,
        help="Save processed images to disk",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Directory to save processed images (default: ./output)",
    )
    args = parser.parse_args()

    # Load config
    from src.config_loader import load_config

    config_path = args.config or str(Path(__file__).parent.parent / "config" / "default.yaml")
    config = load_config(config_path)

    # Apply CLI overrides
    pipe_cfg = config.get("pipeline", {})
    data_cfg = config.get("data", {})
    decode_cfg = config.get("decode", {})
    transforms_cfg = config.get("transforms", {})
    resize_cfg = transforms_cfg.get("resize", {})

    batch_size = args.batch_size or pipe_cfg.get("batch_size", 4)
    num_threads = args.num_threads or pipe_cfg.get("num_threads", 4)
    device_id = args.device_id if args.device_id is not None else pipe_cfg.get("device_id", 0)
    images_dir = args.images_dir or data_cfg.get("images_dir", "./data/images")
    resize_h = args.resize_height or resize_cfg.get("height", 224)
    resize_w = args.resize_width or resize_cfg.get("width", 224)
    decode_device = decode_cfg.get("device", "mixed")
    output_type = decode_cfg.get("output_type", "RGB")

    # Validate images directory
    if not Path(images_dir).is_dir():
        logger.error("Images directory not found: %s", images_dir)
        sys.exit(1)

    # Collect image files
    from src.data.sources import load_images_from_directory, load_image_bytes

    file_paths = load_images_from_directory(images_dir)
    if not file_paths:
        logger.error("No image files found in %s", images_dir)
        sys.exit(1)

    logger.info("Processing %d images with batch_size=%d", len(file_paths), batch_size)
    logger.info("Resize target: %d x %d", resize_h, resize_w)

    # Build pipeline
    from src.pipeline.image_pipeline import create_preprocess_pipeline

    pipe = create_preprocess_pipeline(
        source_name="encoded_images",
        decode_device=decode_device,
        output_type=output_type,
        resize_height=resize_h,
        resize_width=resize_w,
        normalize=args.normalize,
        batch_size=batch_size,
        num_threads=num_threads,
        device_id=device_id,
        exec_dynamic=True,
        prefetch_queue_depth=1,
    )
    pipe.build()
    logger.info("Pipeline built successfully on GPU %d", device_id)

    # Process images in batches
    from nvidia.dali.plugin.pytorch.torch_utils import to_torch_tensor

    total_processed = 0
    batch_idx = 0

    for i in range(0, len(file_paths), batch_size):
        batch_files = file_paths[i : i + batch_size]
        batch_data = [
            np.expand_dims(load_image_bytes(f), axis=0) for f in batch_files
        ]

        # Pad incomplete batches
        while len(batch_data) < batch_size:
            batch_data.append(batch_data[-1])

        batch_array = np.concatenate(batch_data, axis=0)
        output = pipe.run(encoded_images=batch_array)

        actual_count = len(batch_files)
        for j in range(actual_count):
            tensor = to_torch_tensor(output[0][j], copy=False)
            total_processed += 1

            if args.save_output:
                _save_tensor_as_image(tensor, args.output_dir, batch_idx, j)

        batch_idx += 1
        logger.info(
            "Batch %d: processed %d images (shape: %s)",
            batch_idx,
            actual_count,
            list(tensor.shape),
        )

    logger.info("Pipeline complete. Processed %d images total.", total_processed)


def _save_tensor_as_image(tensor, output_dir: str, batch_idx: int, sample_idx: int) -> None:
    """Save a GPU tensor as a PNG image."""
    from PIL import Image

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    img_array = tensor.cpu().numpy()
    # Handle CHW vs HWC layout
    if img_array.ndim == 3 and img_array.shape[0] in (1, 3):
        img_array = np.transpose(img_array, (1, 2, 0))
    if img_array.dtype != np.uint8:
        img_array = np.clip(img_array * 255, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array.squeeze())
    save_path = Path(output_dir) / f"batch{batch_idx:04d}_img{sample_idx:04d}.png"
    img.save(save_path)


if __name__ == "__main__":
    main()
