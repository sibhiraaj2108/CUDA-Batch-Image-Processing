# Demonstration Outline (5–10 Minutes)

A concise speaking guide for presenting the **CUDA Batch Image Processing & Enhancement Pipeline**.

1. **Introduction (0:00–0:45)**
   - Goal: Process 1,000 32×32 RGB images in batches of 100 using NVIDIA CUDA C++.
   - Five stages per image: Grayscale, Gaussian Blur, Sobel Edge Detection, Binary Thresholding, and Sharpening.

2. **Dataset & Pipeline (0:45–1:45)**
   - Show `scripts/download_dataset.py` (scikit-learn Handwritten Digits resized to 32×32 RGB PNGs).
   - Explain the 5,000 expected output images.

3. **CUDA Implementation (1:45–3:30)**
   - Walk through `src/image_processing.cu`: 256 threads/block, `__constant__` memory for filter weights, RAII device memory, CUDA events, and error-checking macros.

4. **CPU Reference & Validation (3:30–4:30)**
   - Show `src/cpu_processing.cpp` and `tests/validate_output.py` (pixel-by-pixel CPU/GPU comparison + independent NumPy check).

5. **Live Run & Results (4:30–7:00)**
   - Run `nvidia-smi`, `nvcc --version`, and `bash run.sh`.
   - Review `results/performance_results.csv`, `results/validation.txt`, and `results/image_comparison.png`.
   - Discuss kernel time vs. host-device transfer overhead for small 32×32 images.
