#!/usr/bin/env python3
"""Run the DALI pipeline using the built-in file reader.

Reads images from an ImageNet-style directory layout (root/class_name/image.jpg)
using fn.readers.file, decodes and resizes them, and iterates through the
dataset using DALIGenericIterator.

Usage:
    python scripts/run_file_reader.py --file_root ./data/imagenet/train
    python scripts/run_file_reader.py --file_root ./data/images --resize_height 320 --resize_width 320
    python scripts/run_file_reader.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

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
        "--file_root",
        type=str,
        required=True,
        help="Root directory containing image files (or class subdirectories)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Number of images per batch (default: 4)",
    )
    parser.add_argument(
        "--num_threads",
        type=int,
        default=4,
        help="Number of CPU threads (default: 4)",
    )
    parser.add_argument(
        "--device_id",
        type=int,
        default=0,
        help="GPU device index (default: 0)",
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
    parser.add_argument(
        "--max_batches",
        type=int,
        default=0,
        help="Maximum number of batches to process (0 = all, default: 0)",
    )
    args = parser.parse_args()

    if not Path(args.file_root).is_dir():
        logger.error("File root directory not found: %s", args.file_root)
        sys.exit(1)

    from src.pipeline.image_pipeline import create_file_reader_pipeline
    from src.output.pytorch_output import create_pytorch_iterator

    pipe = create_file_reader_pipeline(
        file_root=args.file_root,
        resize_height=args.resize_height,
        resize_width=args.resize_width,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        device_id=args.device_id,
    )
    pipe.build()
    logger.info("Pipeline built. Reading from: %s", args.file_root)

    iterator = create_pytorch_iterator(
        pipeline=pipe,
        output_map=["images", "labels"],
        reader_name="Reader",
    )

    total_images = 0
    for batch_idx, data in enumerate(iterator):
        images = data[0]["images"]
        labels = data[0]["labels"]
        total_images += images.shape[0]

        logger.info(
            "Batch %d: images=%s, labels=%s, device=%s",
            batch_idx + 1,
            list(images.shape),
            list(labels.shape),
            images.device,
        )

        if args.max_batches > 0 and (batch_idx + 1) >= args.max_batches:
            logger.info("Reached max_batches limit (%d)", args.max_batches)
            break

    logger.info("Complete. Processed %d images total.", total_images)


if __name__ == "__main__":
    main()
