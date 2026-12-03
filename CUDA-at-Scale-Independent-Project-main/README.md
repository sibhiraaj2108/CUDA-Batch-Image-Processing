# CUDA Batch Image Processing & Enhancement Pipeline

**Author:** Sibhiraaj R (`sibhiraaj2108`)  
**Repository:** [CUDA-Batch-Image-Processing](https://github.com/sibhiraaj2108/CUDA-Batch-Image-Processing)  
**Tech Stack:** NVIDIA CUDA C++, C++17, Python 3, NumPy, Pillow, Matplotlib, scikit-learn

---

## Overview

This repository implements a high-throughput, GPU-accelerated batch image processing pipeline using NVIDIA CUDA C++. Given a collection of 1,000 input images (32×32 RGB PNGs derived from the scikit-learn Handwritten Digits dataset), the application executes five sequential image-enhancement stages on every image:

1. **RGB-to-Grayscale Conversion** — integer luminance weighting
2. **Gaussian Blur** — 3×3 smoothing kernel with edge replication
3. **Sobel Edge Detection** — horizontal and vertical gradient magnitude
4. **Binary Thresholding** — configurable intensity cutoff (default: `128`)
5. **Image Sharpening** — 3×3 cross-shaped sharpening filter with clamping

A sequential CPU reference implementation runs alongside the GPU pipeline so that every output pixel can be verified for exactness. An independent Python/NumPy validation suite (`tests/validate_output.py`) also cross-checks the saved PNG outputs.

---

## Pipeline Architecture

```text
  scikit-learn Digits (8x8)
             │
             ▼
  scripts/download_dataset.py  ──► 1,000 RGB PNGs (32x32) in dataset/images/
             │
             ▼
     Batch Image Loader (default batch size: 100)
        ╱          ╲
       ▼            ▼
  CPU Reference   Host -> Device (cudaMemcpy)
       │            │
       │          5 CUDA Kernels (256 threads/block):
       │            1. Grayscale
       │            2. Gaussian Blur
       │            3. Sobel Edge Detection
       │            4. Binary Thresholding
       │            5. Sharpening
       │            │
       │          Device -> Host (cudaMemcpy)
        ╲          ╱
         ▼        ▼
   Pixel-by-Pixel Verification
             │
             ▼
   5,000 Output PNGs + CSV Timings + Charts
```

---

## Key CUDA Concepts Demonstrated

- **Custom Kernels:** Five distinct `__global__` kernels mapping 1D thread grids directly to pixel indices.
- **Constant Memory (`__constant__`):** Stores shared 1D filter weights (`[1, 2, 1]`) for fast cached reads across threads.
- **Device Memory Management:** RAII-style wrappers around `cudaMalloc` / `cudaFree` to prevent memory leaks.
- **CUDA Events:** `cudaEventRecord` and `cudaEventElapsedTime` for accurate kernel-only timing.
- **Host/Device Transfers:** Batched `cudaMemcpy` operations to amortize PCIe transfer overhead.
- **Error Checking:** Macro-wrapped CUDA runtime and kernel-launch error checks.

---

## Algorithms

| Stage | Operation | Details |
|---|---|---|
| 1 | **Grayscale** | `Y = (77R + 150G + 29B + 128) >> 8` |
| 2 | **Gaussian Blur** | 3×3 kernel `[1 2 1; 2 4 2; 1 2 1] / 16` with border replication |
| 3 | **Sobel Edges** | `min(255, |Gx| + |Gy|)` computed on the blurred image |
| 4 | **Threshold** | `255` if `pixel >= threshold` else `0` (default `128`) |
| 5 | **Sharpen** | 3×3 cross kernel `[0 -1 0; -1 5 -1; 0 -1 0]` clamped to `[0, 255]` |

---

## Project Structure

```text
CUDA-at-Scale-Independent-Project-main/
├── Makefile                    # Build configuration for nvcc
├── run.sh                      # End-to-end build, run, validate, and plot script
├── requirements.txt            # Python dependencies
├── dataset/
│   ├── README.md
│   └── images/                 # 1,000 prepared 32x32 RGB PNGs
├── src/
│   ├── main.cu                 # CLI entry point, batch loop, timing, & verification
│   ├── image_processing.cu/.h  # CUDA kernels & GPU memory helpers
│   └── cpu_processing.cpp/.h   # Sequential CPU reference implementation
├── scripts/
│   ├── download_dataset.py     # Generates 1,000 32x32 RGB PNGs from scikit-learn
│   ├── benchmark.py            # Scalability benchmark (100/250/500/1000 images)
│   └── visualize_results.py    # Generates comparison & performance charts
├── tests/
│   └── validate_output.py      # Independent NumPy-based output verification
└── results/                    # Generated logs, CSVs, and charts
```

---

## Quick Start

### Prerequisites
- NVIDIA GPU with CUDA Toolkit (`nvcc`)
- `g++` (C++17)
- Python 3.8+

### 1. Install Python Dependencies
```bash
python3 -m pip install -r requirements.txt
```

### 2. Run the Full Pipeline
```bash
bash run.sh
```
This script prepares the dataset (if needed), compiles the CUDA binary via `make`, runs the batch processor, validates all 5,000 output images with NumPy, and generates performance plots in `results/`.

### 3. Run Scalability Benchmarks (Optional)
```bash
python3 scripts/benchmark.py
```
Evaluates execution time and speedup across 100, 250, 500, and 1,000 images.
