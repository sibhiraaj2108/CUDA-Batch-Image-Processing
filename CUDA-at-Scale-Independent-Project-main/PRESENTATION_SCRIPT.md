# 5–10 Minute Capstone Demonstration Guide

Use this as a speaking outline. Record the actual terminal run and show your own generated results; do not quote performance values until the project has run on your GPU.

## Suggested timing (about 7 minutes)

### 0:00–0:45 — Problem and goal
- Introduce the project: GPU-accelerated batch image processing with NVIDIA CUDA C++.
- Explain why batch processing is useful: the same pixel-level operations can be applied to many images in parallel.
- State the target workload: 1,000 small handwritten-digit images, processed in batches of 100.

### 0:45–1:45 — Dataset and workflow
- Show `scripts/download_dataset.py` and explain that it prepares 1,000 images from scikit-learn's Handwritten Digits dataset.
- Show the pipeline: RGB-to-grayscale, Gaussian blur, Sobel edges, thresholding, and sharpening.
- Explain that each input produces five output images.

### 1:45–3:30 — CUDA implementation
- Open `src/image_processing.cu`.
- Explain that CUDA threads are assigned to pixels and that the grid uses 256 threads per block by default.
- Point out the five kernels and the constant-memory filter weights.
- Explain device allocation, host-to-device/device-to-host copies, CUDA events, and error checks.

### 3:30–4:30 — CPU reference and correctness
- Show `src/cpu_processing.cpp` as the sequential reference implementation.
- Explain that CPU and GPU outputs are compared pixel by pixel.
- Show `tests/validate_output.py`, which independently checks saved PNGs against a NumPy reference.

### 4:30–6:00 — Live execution
- Run `nvidia-smi` and `nvcc --version` to identify the GPU and CUDA toolkit.
- Run `bash run.sh` and show the build log and batch progress.
- Show the generated `results/performance_results.csv`, `results/validation.txt`, and image comparison figure.

### 6:00–7:00 — Results and reflection
- Report your actual CPU time, GPU kernel time, GPU total time, speedup, and mismatch count from the generated files.
- Explain whether the GPU was faster for this small-image workload and discuss launch/transfer overhead if relevant.
- Mention one challenge you encountered and how you solved it.

### Optional extension (to reach 8–10 minutes)
- Run `python3 scripts/benchmark.py` and discuss the 100/250/500/1,000-image scalability comparison.
- Describe future work such as pinned memory, CUDA streams, shared-memory tiling, or higher-resolution natural images.

## Evidence checklist before recording
- [ ] A real successful CUDA build log exists.
- [ ] `results/execution_log.txt` shows all batches completed.
- [ ] `results/validation.txt` reports zero CPU/GPU and independent NumPy mismatches.
- [ ] `results/performance_results.csv` contains measured timings.
- [ ] `results/image_comparison.png` shows original and processed images.
- [ ] `results/nvidia_smi.txt` and `results/cuda_version.txt` identify the execution environment.
