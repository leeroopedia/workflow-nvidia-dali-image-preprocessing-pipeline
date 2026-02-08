"""DALI pipeline definitions for image decoding and preprocessing.

Provides pipeline factory functions using the @pipeline_def decorator.
Supports both simple decoding and full preprocessing chains with
configurable transformations.

Reference:
    NVIDIA DALI docs/examples/zoo/images/decode.py
    NVIDIA DALI docs/examples/zoo/images/decode_and_transform_pytorch.py
"""

from typing import List, Optional, Tuple

from nvidia.dali.pipeline import pipeline_def
import nvidia.dali.fn as fn
import nvidia.dali.types as types


@pipeline_def
def create_decode_pipeline(
    source_name: str = "encoded_images",
    decode_device: str = "mixed",
    output_type: str = "RGB",
    jpeg_fancy_upsampling: bool = True,
    use_fast_idct: bool = False,
):
    """Create a pipeline that decodes images from an external source.

    Uses fn.external_source to accept encoded image bytes fed at runtime,
    and fn.decoders.image for GPU-accelerated decoding.

    Args:
        source_name: Name identifier for the external source input.
        decode_device: Device for decoding — "mixed" for GPU, "cpu" for CPU.
        output_type: Color format — "RGB", "BGR", or "GRAY".
        jpeg_fancy_upsampling: Enable higher-quality chroma upsampling.
        use_fast_idct: Use faster but lower-quality IDCT for JPEG.

    Returns:
        Decoded image DataNode on GPU.
    """
    dali_output_type = _resolve_image_type(output_type)

    inputs = fn.external_source(
        device="cpu",
        name=source_name,
        no_copy=False,
        blocking=True,
        dtype=types.UINT8,
    )

    decoded = fn.decoders.image(
        inputs,
        device=decode_device,
        output_type=dali_output_type,
        jpeg_fancy_upsampling=jpeg_fancy_upsampling,
        use_fast_idct=use_fast_idct,
    )

    return decoded


@pipeline_def
def create_preprocess_pipeline(
    source_name: str = "images",
    decode_device: str = "mixed",
    output_type: str = "RGB",
    jpeg_fancy_upsampling: bool = True,
    use_fast_idct: bool = False,
    resize_height: int = 224,
    resize_width: int = 224,
    interp_type: str = "INTERP_LINEAR",
    antialias: bool = False,
    normalize: bool = False,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
    output_layout: str = "CHW",
    mirror_probability: float = 0.0,
    crop_height: Optional[int] = None,
    crop_width: Optional[int] = None,
):
    """Create a full preprocessing pipeline: decode, resize, and optionally normalize.

    Chains together external source input, GPU image decoding, resizing,
    and optional crop-mirror-normalize for deep learning frameworks.

    Args:
        source_name: Name identifier for the external source input.
        decode_device: Device for decoding — "mixed" or "cpu".
        output_type: Color format — "RGB", "BGR", or "GRAY".
        jpeg_fancy_upsampling: Enable higher-quality chroma upsampling.
        use_fast_idct: Use faster but lower-quality IDCT for JPEG.
        resize_height: Target height after resize.
        resize_width: Target width after resize.
        interp_type: Interpolation method name (e.g., "INTERP_LINEAR").
        antialias: Enable anti-aliasing filter during resize.
        normalize: Whether to apply crop_mirror_normalize.
        mean: Per-channel mean values (pre-scaled by 255 for uint8 input).
        std: Per-channel std values (pre-scaled by 255 for uint8 input).
        output_layout: Tensor layout string — "CHW" or "HWC".
        mirror_probability: Probability of horizontal flip (0.0 to 1.0).
        crop_height: Crop height (defaults to resize_height if not set).
        crop_width: Crop width (defaults to resize_width if not set).

    Returns:
        Preprocessed image DataNode.
    """
    dali_output_type = _resolve_image_type(output_type)
    dali_interp_type = _resolve_interp_type(interp_type)

    encoded_images = fn.external_source(name=source_name, no_copy=True)

    decoded = fn.decoders.image(
        encoded_images,
        device=decode_device,
        output_type=dali_output_type,
        jpeg_fancy_upsampling=jpeg_fancy_upsampling,
        use_fast_idct=use_fast_idct,
    )

    images = fn.resize(
        decoded,
        size=(resize_height, resize_width),
        interp_type=dali_interp_type,
        antialias=antialias,
    )

    if normalize:
        if mean is None:
            mean = [123.675, 116.28, 103.53]
        if std is None:
            std = [58.395, 57.12, 57.375]

        ch = crop_height if crop_height is not None else resize_height
        cw = crop_width if crop_width is not None else resize_width

        mirror = fn.random.coin_flip(probability=mirror_probability)
        images = fn.crop_mirror_normalize(
            images,
            dtype=types.FLOAT,
            output_layout=output_layout,
            crop=(ch, cw),
            mean=mean,
            std=std,
            mirror=mirror,
        )

    return images


@pipeline_def
def create_file_reader_pipeline(
    file_root: str,
    decode_device: str = "mixed",
    output_type: str = "RGB",
    resize_height: int = 224,
    resize_width: int = 224,
    interp_type: str = "INTERP_LINEAR",
    antialias: bool = False,
    random_shuffle: bool = True,
    shard_id: int = 0,
    num_shards: int = 1,
):
    """Create a pipeline that reads images from a directory tree.

    Uses fn.readers.file to read images from an ImageNet-style directory
    layout (root/class_name/image.jpg), then decodes and resizes them.

    Args:
        file_root: Root directory containing class subdirectories.
        decode_device: Device for decoding — "mixed" or "cpu".
        output_type: Color format — "RGB", "BGR", or "GRAY".
        resize_height: Target height after resize.
        resize_width: Target width after resize.
        interp_type: Interpolation method name.
        antialias: Enable anti-aliasing filter during resize.
        random_shuffle: Shuffle file order each epoch.
        shard_id: Shard index for distributed processing.
        num_shards: Total number of shards.

    Returns:
        Tuple of (images DataNode, labels DataNode).
    """
    dali_output_type = _resolve_image_type(output_type)
    dali_interp_type = _resolve_interp_type(interp_type)

    jpegs, labels = fn.readers.file(
        file_root=file_root,
        shard_id=shard_id,
        num_shards=num_shards,
        random_shuffle=random_shuffle,
        pad_last_batch=True,
        name="Reader",
    )

    decoded = fn.decoders.image(
        jpegs,
        device=decode_device,
        output_type=dali_output_type,
    )

    images = fn.resize(
        decoded,
        size=(resize_height, resize_width),
        interp_type=dali_interp_type,
        antialias=antialias,
    )

    return images, labels


def _resolve_image_type(name: str) -> types.DALIImageType:
    """Map a string image type name to a DALI enum value."""
    mapping = {
        "RGB": types.RGB,
        "BGR": types.BGR,
        "GRAY": types.GRAY,
    }
    if name not in mapping:
        raise ValueError(f"Unknown output_type '{name}'. Expected one of: {list(mapping.keys())}")
    return mapping[name]


def _resolve_interp_type(name: str) -> types.DALIInterpType:
    """Map a string interpolation type name to a DALI enum value."""
    mapping = {
        "INTERP_LINEAR": types.INTERP_LINEAR,
        "INTERP_CUBIC": types.INTERP_CUBIC,
        "INTERP_NN": types.INTERP_NN,
        "INTERP_TRIANGULAR": types.INTERP_TRIANGULAR,
        "INTERP_LANCZOS3": types.INTERP_LANCZOS3,
        "INTERP_GAUSSIAN": types.INTERP_GAUSSIAN,
    }
    if name not in mapping:
        raise ValueError(f"Unknown interp_type '{name}'. Expected one of: {list(mapping.keys())}")
    return mapping[name]
