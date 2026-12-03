# CUDA Batch Image Processing and Enhancement

**GPU Specialization Capstone — NVIDIA CUDA C++**

This project processes a batch of handwritten-digit images with five custom CUDA kernels. It demonstrates GPU parallelism, device-memory management, constant memory, CUDA events, batch processing, CPU/GPU comparison, independent output validation, and performance measurement.

> **Important submission note:** The source code and reproducible scripts are included. No GPU benchmark results are fabricated or pre-filled. Run the project on a CUDA-enabled NVIDIA GPU and commit the generated `results/` evidence before submitting your public repository URL.

## Project goal

Process 1,000 small handwritten-digit images in one application run. For every input image, generate five output images:

1. RGB to grayscale
2. Gaussian blur
3. Sobel edge detection
4. Binary thresholding
5. Image sharpening

The default configuration uses batches of 100 images and 256 CUDA threads per block. Each CUDA thread handles one pixel. A sequential CPU implementation provides a reference output, and the program compares CPU and GPU results pixel by pixel.

## Why this project is useful

Image-processing pipelines are common in computer vision, document analysis, medical imaging, and video applications. Many pixel operations can be parallelized because each output pixel performs a small, predictable calculation. This project demonstrates how CUDA maps that work onto GPU threads and measures the effects of kernel execution and memory transfers.

## Architecture

```text
Scikit-learn Digits dataset
          |
          v
  Dataset preparation (32x32 RGB PNG)
          |
          v
     Batch image loader
       /          \
      v            v
 CPU reference   Host-to-device copy
      |            |
      |        CUDA kernels (GPU)
      |        1. Grayscale
      |        2. Gaussian blur
      |        3. Sobel edges
      |        4. Threshold
      |        5. Sharpen
      |            |
      |        Device-to-host copy
      \            /
       v          v
       Pixel-by-pixel comparison
                 |
        Save 5 output images/input
                 |
       Independent NumPy validation
                 |
      CSV timings, logs and charts
```

## CUDA techniques demonstrated

| Technique | How it is used |
|---|---|
| CUDA kernels | Five kernels process image pixels in parallel. |
| Thread/block indexing | One-dimensional grid; each thread handles one pixel. |
| Device memory | Input and intermediate/output buffers use `cudaMalloc` and are released with RAII wrappers. |
| Constant memory | The Gaussian/Sobel 1-D filter weights `[1, 2, 1]` are stored in `__constant__` memory. |
| CUDA events | Measure kernel-only elapsed time. |
| Host/device transfers | Copy RGB input to the GPU and five result buffers back to the CPU. |
| Error checking | CUDA runtime calls and kernel launches are checked. |
| Batch processing | Process multiple images in each invocation of the kernels. |

## Algorithms

### 1. Grayscale conversion

The RGB intensity is calculated with integer luminance weights:

`Y = (77R + 150G + 29B + 128) / 256`

### 2. Gaussian blur

A 3×3 Gaussian-like filter reduces local noise:

```text
1  2  1
2  4  2
1  2  1
```

The result is normalized by 16. Border pixels use edge replication.

### 3. Sobel edge detection

Horizontal and vertical Sobel gradients are calculated from the blurred image. The output magnitude is `min(255, abs(Gx) + abs(Gy))`.

### 4. Binary thresholding

Pixels greater than or equal to the configurable threshold become 255; the remaining pixels become 0. The default threshold is 128.

### 5. Sharpening

A cross-shaped 3×3 sharpening filter is applied to the blurred image:

```text
 0  -1   0
-1   5  -1
 0  -1   0
```

Output values are clamped to the 0–255 range.

## Dataset

The project uses the Handwritten Digits dataset distributed through scikit-learn (`sklearn.datasets.load_digits`). The preparation script deterministically selects the first 1,000 images, scales intensities, resizes each image from 8×8 to 32×32, converts it to RGB, and saves PNG files. The archive includes the prepared 1,000 input PNG files in `dataset/images/`; the script can regenerate them.

- Dataset source: [scikit-learn load_digits documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- Input images: 1,000
- Input dimensions: 32×32 pixels
- Input format: RGB PNG
- Expected outputs: 5,000 grayscale PNGs (five per input)

## Requirements

- Linux environment (Ubuntu or Google Colab GPU runtime)
- NVIDIA GPU and compatible NVIDIA driver
- CUDA Toolkit (`nvcc`)
- C++17-compatible host compiler and GNU Make
- OpenCV development package and `pkg-config`
- Python 3.9+ and pip

Python dependencies are listed in `requirements.txt`: NumPy, pandas, Matplotlib, Pillow, and scikit-learn.

## Installation

On Ubuntu, install system dependencies:

```bash
sudo apt-get update
sudo apt-get install -y build-essential make pkg-config libopencv-dev
```

Check that the GPU and CUDA compiler are available:

```bash
nvidia-smi
nvcc --version
pkg-config --modversion opencv4
```

Install Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Google Colab GPU setup

1. Open a new notebook in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Upload/extract this project archive into the Colab session, or clone your public repository.
4. In a notebook cell, install the system and Python dependencies:

```bash
!nvidia-smi
!nvcc --version
!apt-get update -qq
!apt-get install -y -qq build-essential make pkg-config libopencv-dev
!python3 -m pip install -r requirements.txt
```

5. Change to the extracted project directory and run `!bash run.sh`. Keep the generated `results/` directory for your submission evidence.

## Build and run

From the project root:

```bash
make clean
make build
```

Run the complete default experiment:

```bash
bash run.sh
```

`run.sh` checks the GPU and CUDA compiler, prepares the dataset, compiles the application, processes the 1,000 images in batches, validates outputs, and generates visualizations. It saves build and execution logs under `results/`.

You can also run the executable manually after preparing the dataset and compiling:

```bash
python3 scripts/download_dataset.py --limit 1000
make build
./image_processor \
  --input dataset/images \
  --output output \
  --results results \
  --operation all \
  --limit 1000 \
  --batch-size 100 \
  --threads 256 \
  --threshold 128 \
  --benchmark
```

Display CLI options:

```bash
./image_processor --help
```

## Command-line arguments

| Argument | Meaning | Default |
|---|---|---|
| `--input` | Input PNG directory | `dataset/images` |
| `--output` | Processed image directory | `output` |
| `--results` | CSV and summary directory | `results` |
| `--batch-size` | Images per batch | `100` |
| `--threads` | CUDA threads per block | `256` |
| `--limit` | Number of images to process | `1000` |
| `--threshold` | Binary threshold, 0–255 | `128` |
| `--operation` | Pipeline mode; currently `all` | `all` |
| `--benchmark` | Accepted benchmark flag; timings are always collected | off |
| `--help` | Show supported options | — |

## Performance measurement

The application reports three timing values per batch:

- **CPU time:** sequential CPU reference processing.
- **GPU kernel time:** CUDA-event timing around the five kernel launches.
- **GPU total time:** elapsed time for the GPU processing function, including allocation, transfers, kernel execution, and output copies.

The reported speedup is calculated as `CPU total time / GPU total time`. GPU speedup is workload- and hardware-dependent; small images may be affected by kernel-launch and transfer overhead. Use the measured values from your own run rather than assuming the GPU must be faster.

## Correctness validation

Two checks are performed:

1. The C++ application compares every CPU output pixel with its corresponding GPU output pixel and records mismatch counts in `results/performance_results.csv`.
2. `tests/validate_output.py` independently computes the expected transformations with NumPy and checks the saved PNG images, image dimensions, output names/counts, and timing report.

Run the independent validator after the application has completed:

```bash
python3 tests/validate_output.py
```

A successful run should report 1,000 input images, 5,000 output images, and zero mismatches. The validator fails if expected output files or measurements are missing.

## Scalability experiment

After the main run, execute:

```bash
python3 scripts/benchmark.py
```

This runs four workload sizes (100, 250, 500, and 1,000 images) and writes a summary CSV and scalability chart under `results/benchmarks/` and `results/`.

## Generated outputs

```text
output/
├── grayscale/       # 1,000 images
├── gaussian_blur/   # 1,000 images
├── sobel_edges/     # 1,000 images
├── threshold/       # 1,000 images
└── sharpened/       # 1,000 images

results/
├── nvidia_smi.txt
├── cuda_version.txt
├── gpu_information.txt
├── dataset_information.txt
├── build_log.txt
├── execution_log.txt
├── performance_results.csv
├── validation.txt
├── performance_chart.png
├── image_comparison.png
└── benchmarks/
    └── summary.csv
```

The `results/` evidence files are generated by running the project; they are not pre-populated with invented benchmark data.

## Folder structure

```text
CUDA-Batch-Image-Processing/
├── README.md
├── PRESENTATION_SCRIPT.md
├── SUBMISSION_CHECKLIST.md
├── Makefile
├── run.sh
├── requirements.txt
├── LICENSE
├── src/
│   ├── main.cu
│   ├── image_processing.cu
│   ├── image_processing.h
│   ├── cpu_processing.cpp
│   └── cpu_processing.h
├── scripts/
│   ├── download_dataset.py
│   ├── benchmark.py
│   └── visualize_results.py
├── tests/
│   └── validate_output.py
└── dataset/
    ├── README.md
    └── images/       # prepared sample input dataset
```

## Challenges and learning outcomes

The project provides practical work with image-boundary handling, CUDA indexing, intermediate buffers, host/device data movement, constant memory, timing boundaries, memory lifetime, and CPU/GPU numerical consistency. In the final report, describe the actual challenges you encountered during compilation and execution, and explain how you resolved them.

## Limitations and future work

The current workload uses 32×32 grayscale-origin digits represented as RGB. This is suitable for a repeatable batch demonstration but does not represent high-resolution natural photographs. The current version uses one GPU and the default CUDA stream. Potential extensions include shared-memory tiled convolution, pinned host memory, asynchronous transfers with CUDA streams, larger natural-image datasets, video-frame processing, and profiling with Nsight Systems/Compute.

## Submission evidence

Before submission, run the application on a real CUDA-enabled NVIDIA GPU and commit the resulting logs, CSV reports, validation output, and charts. See [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) and [PRESENTATION_SCRIPT.md](PRESENTATION_SCRIPT.md) for the repository and 5–10 minute demonstration requirements.

Do not claim successful GPU execution or quote performance numbers until you have generated them on your own CUDA environment.
