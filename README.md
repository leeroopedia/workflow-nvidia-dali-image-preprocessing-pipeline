# NVIDIA DALI Image Preprocessing Pipeline

> GPU-accelerated image decoding and transformation pipeline using NVIDIA DALI, providing high-throughput preprocessing for deep learning training and inference workloads.

## Overview

### What is this?

A ready-to-use image preprocessing pipeline built on NVIDIA DALI (Data Loading Library) that offloads image decoding and transformations from CPU to GPU. It reads encoded images, decodes them using hardware-accelerated decoders (nvJPEG, nvImageCodec), applies configurable transformations (resize, crop, normalize, color augmentation), and outputs GPU-resident tensors for downstream consumption.

### Why use this?

Image preprocessing is often the bottleneck in deep learning pipelines. Traditional CPU-based data loading with PIL/OpenCV and PyTorch DataLoader leaves GPUs idle waiting for data. DALI eliminates this bottleneck by:

- Decoding JPEG/PNG images directly on GPU hardware (nvJPEG)
- Running all transformations on GPU, avoiding CPU-GPU data transfer
- Pipelining I/O, decoding, and compute to maximize throughput
- Integrating directly with PyTorch (and TensorFlow) training loops

### When to use this?

- You're training image models and the data pipeline is the bottleneck
- You have high GPU-to-CPU ratio systems (DGX, cloud GPU instances)
- You need to preprocess large batches of images for inference
- You want to replace slow PIL/OpenCV preprocessing with GPU-accelerated alternatives

**Example use cases:**
- ImageNet-scale training data preprocessing
- Real-time inference preprocessing for serving pipelines
- Batch image resizing and normalization for feature extraction
- GPU-accelerated data augmentation for training

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support
- CUDA 12.0+ toolkit installed
- NVIDIA drivers 525+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-dali-image-preprocessing-pipeline.git
cd workflow-nvidia-dali-image-preprocessing-pipeline
pip install -r requirements.txt
```

> **Note:** The `nvidia-dali-cuda120` package requires a compatible NVIDIA GPU. For CUDA 11.x, use `nvidia-dali-cuda110` instead and update `requirements.txt` accordingly.

### Basic Usage

**Process images from a directory (dynamic mode):**
```bash
python scripts/run_pipeline.py --images_dir /path/to/images --resize_height 224 --resize_width 224
```

**Use with PyTorch DataLoader (proxy mode):**
```bash
python scripts/run_with_pytorch.py --images_dir /path/to/images --batch_size 8
```

**Read from ImageNet-style directory with labels:**
```bash
python scripts/run_file_reader.py --file_root /path/to/imagenet/train --batch_size 32
```

---

## Project Structure

```
workflow-nvidia-dali-image-preprocessing-pipeline/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Pipeline configuration
├── src/
│   ├── __init__.py
│   ├── config_loader.py          # YAML config loading
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── image_pipeline.py     # DALI pipeline definitions
│   ├── data/
│   │   ├── __init__.py
│   │   └── sources.py            # Image loading utilities
│   ├── transforms/
│   │   ├── __init__.py
│   │   └── image_transforms.py   # Individual DALI operators
│   └── output/
│       ├── __init__.py
│       └── pytorch_output.py     # PyTorch tensor conversion
├── scripts/
│   ├── run_pipeline.py           # Main entry point (dynamic mode)
│   ├── run_with_pytorch.py       # PyTorch DataLoader integration
│   └── run_file_reader.py        # File reader + iterator mode
├── tests/
│   ├── __init__.py
│   ├── test_data_sources.py
│   └── test_config_loader.py
└── .gitignore
```

**Why this structure?** The project follows a data processing pipeline pattern with clear separation of concerns:
- **`src/pipeline/`** — Pipeline graph definitions using `@pipeline_def`
- **`src/data/`** — Data ingestion (file reading, external sources)
- **`src/transforms/`** — Individual transformation operators (decode, resize, normalize)
- **`src/output/`** — Framework-specific output adapters (PyTorch tensors, iterators)
- **`scripts/`** — Entry points for different execution modes

---

## Configuration

All settings are controlled via `config/default.yaml` and can be overridden with CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `pipeline.batch_size` | Images per batch | `4` |
| `pipeline.num_threads` | CPU worker threads | `4` |
| `pipeline.device_id` | GPU device index | `0` |
| `decode.device` | Decode device (`"mixed"` for GPU) | `"mixed"` |
| `decode.output_type` | Color format (`RGB`, `BGR`, `GRAY`) | `"RGB"` |
| `transforms.resize.height` | Target height in pixels | `224` |
| `transforms.resize.width` | Target width in pixels | `224` |
| `transforms.crop_mirror_normalize.mean` | ImageNet channel means | `[123.675, 116.28, 103.53]` |
| `transforms.crop_mirror_normalize.std` | ImageNet channel stds | `[58.395, 57.12, 57.375]` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows 5 steps, matching the DALI processing pattern:

#### 1. Choose Execution Mode

DALI offers two modes:
- **Pipeline mode** (`@pipeline_def`): Defines a static computation graph optimized for throughput. Use for production training.
- **Dynamic mode** (`exec_dynamic=True`): Imperative operator calls for flexibility. Use for experimentation.

Both modes use the same GPU-accelerated operators.

#### 2. Configure Data Source

Two input methods are supported:

- **`fn.external_source`**: Feed encoded image bytes programmatically from Python. Used in `run_pipeline.py` and `run_with_pytorch.py`.
- **`fn.readers.file`**: Read directly from a directory tree. Used in `run_file_reader.py`. Supports ImageNet-style layout with class subdirectories.

#### 3. Decode Images on GPU

Uses `fn.decoders.image` with `device="mixed"` — parses JPEG/PNG headers on CPU, decodes pixel data on GPU using nvJPEG hardware. Supports RGB, BGR, and grayscale output.

#### 4. Apply Transformations

Chain operators as needed:
- `fn.resize` — scale to target dimensions
- `fn.crop_mirror_normalize` — fused crop + flip + normalize (for training)
- `fn.color_twist` — brightness/contrast/saturation/hue augmentation
- `fn.decoders.image_random_crop` — fused decode + random crop

#### 5. Output Processed Data

- **Direct mode**: `pipeline.run()` returns GPU TensorLists, convert with `to_torch_tensor()`
- **Iterator mode**: `DALIGenericIterator` wraps the pipeline as a PyTorch-compatible iterator
- **Proxy mode**: `DALIServer` + `DataLoader` integrates with standard PyTorch datasets

### Advanced Options

```bash
# Apply ImageNet normalization (CHW layout, float32 output)
python scripts/run_pipeline.py --images_dir ./data --normalize

# Save processed images to disk
python scripts/run_pipeline.py --images_dir ./data --save_output --output_dir ./output

# Limit number of batches processed
python scripts/run_file_reader.py --file_root ./data --max_batches 10

# Use specific GPU
python scripts/run_pipeline.py --images_dir ./data --device_id 1
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

> **Note:** Pipeline-level tests require an NVIDIA GPU with DALI installed. The included tests cover data loading and configuration logic which run on CPU.

### Code Style

The project uses type hints throughout and follows standard Python conventions. Run linting with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [NVIDIA DALI GitHub Repository](https://github.com/NVIDIA/DALI)
- [DALI Documentation](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html)
- [DALI Getting Started Guide](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/examples/getting_started.html)
- [DALI PyTorch Plugin](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/plugins/pytorch_dali_proxy.html)

---

## License

Apache License 2.0 — see [NVIDIA DALI License](https://github.com/NVIDIA/DALI/blob/main/LICENSE) for details.
