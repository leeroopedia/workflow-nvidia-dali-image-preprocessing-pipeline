"""Individual DALI image transformation operators.

These functions wrap DALI fn.* operators with sensible defaults and
type-safe parameters. They are designed to be composed within a
@pipeline_def function or used standalone in dynamic mode.

Reference:
    NVIDIA DALI docs/examples/zoo/images/decode_and_transform_pytorch.py
    NVIDIA DALI docs/examples/use_cases/pytorch/resnet50/main.py
"""

from typing import List, Optional, Tuple

import nvidia.dali.fn as fn
import nvidia.dali.types as types


def decode_images(
    encoded_input,
    device: str = "mixed",
    output_type: types.DALIImageType = types.RGB,
    jpeg_fancy_upsampling: bool = True,
    use_fast_idct: bool = False,
):
    """Decode encoded image bytes to pixel tensors.

    Args:
        encoded_input: DataNode containing encoded image bytes.
        device: "mixed" for CPU parse + GPU decode, "cpu" for all-CPU.
        output_type: Output color format (types.RGB, types.BGR, types.GRAY).
        jpeg_fancy_upsampling: Higher-quality chroma upsampling for JPEG.
        use_fast_idct: Faster but lower-quality IDCT for JPEG decoding.

    Returns:
        Decoded image DataNode, shape [H, W, C].
    """
    return fn.decoders.image(
        encoded_input,
        device=device,
        output_type=output_type,
        jpeg_fancy_upsampling=jpeg_fancy_upsampling,
        use_fast_idct=use_fast_idct,
    )


def decode_images_random_crop(
    encoded_input,
    device: str = "mixed",
    output_type: types.DALIImageType = types.RGB,
    random_aspect_ratio: Optional[List[float]] = None,
    random_area: Optional[List[float]] = None,
    num_attempts: int = 100,
):
    """Fused decode and random crop — more efficient than separate operations.

    Args:
        encoded_input: DataNode containing encoded image bytes.
        device: "mixed" for CPU parse + GPU decode.
        output_type: Output color format.
        random_aspect_ratio: Aspect ratio range for random crop [min, max].
        random_area: Area fraction range for random crop [min, max].
        num_attempts: Maximum attempts to find a valid crop.

    Returns:
        Decoded and randomly cropped image DataNode.
    """
    if random_aspect_ratio is None:
        random_aspect_ratio = [0.75, 1.33]
    if random_area is None:
        random_area = [0.08, 1.0]

    return fn.decoders.image_random_crop(
        encoded_input,
        device=device,
        output_type=output_type,
        random_aspect_ratio=random_aspect_ratio,
        random_area=random_area,
        num_attempts=num_attempts,
    )


def resize_images(
    images,
    height: int = 224,
    width: int = 224,
    interp_type: types.DALIInterpType = types.INTERP_LINEAR,
    antialias: bool = False,
):
    """Resize images to target dimensions.

    Args:
        images: Decoded image DataNode.
        height: Target height in pixels.
        width: Target width in pixels.
        interp_type: Interpolation method.
        antialias: Apply anti-aliasing filter.

    Returns:
        Resized image DataNode, shape [height, width, C].
    """
    return fn.resize(
        images,
        size=(height, width),
        interp_type=interp_type,
        antialias=antialias,
    )


def crop_mirror_normalize(
    images,
    crop: Tuple[int, int] = (224, 224),
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
    output_layout: str = "CHW",
    mirror_probability: float = 0.0,
):
    """Fused crop, horizontal flip, and normalization.

    Converts images to float32 with the specified layout and applies
    ImageNet-style normalization by default.

    Args:
        images: Image DataNode (HWC layout, uint8 or float).
        crop: (height, width) crop dimensions.
        mean: Per-channel means, pre-scaled for uint8 (e.g., [123.675, 116.28, 103.53]).
        std: Per-channel stds, pre-scaled for uint8 (e.g., [58.395, 57.12, 57.375]).
        output_layout: Output tensor layout — "CHW" for PyTorch, "HWC" for TensorFlow.
        mirror_probability: Probability of horizontal flip (0.0 = no flip).

    Returns:
        Normalized float32 image DataNode.
    """
    if mean is None:
        mean = [123.675, 116.28, 103.53]
    if std is None:
        std = [58.395, 57.12, 57.375]

    mirror = fn.random.coin_flip(probability=mirror_probability)

    return fn.crop_mirror_normalize(
        images,
        dtype=types.FLOAT,
        output_layout=output_layout,
        crop=crop,
        mean=mean,
        std=std,
        mirror=mirror,
    )


def color_twist(
    images,
    brightness: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    hue: float = 0.0,
):
    """Apply color jitter augmentation.

    Args:
        images: Decoded image DataNode.
        brightness: Brightness adjustment factor.
        contrast: Contrast adjustment factor.
        saturation: Saturation adjustment factor.
        hue: Hue rotation in degrees.

    Returns:
        Color-adjusted image DataNode.
    """
    return fn.color_twist(
        images,
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        hue=hue,
    )
