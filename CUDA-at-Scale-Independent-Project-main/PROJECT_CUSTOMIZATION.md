# Project Customization Notes

This capstone implementation extends the core CUDA batch image-processing pipeline with a fifth enhancement stage and full end-to-end automation:

- **Fifth Kernel (`sharpen`):** Added a 3×3 cross-shaped sharpening CUDA kernel and its matching sequential CPU reference function.
- **Expanded Output:** Each input image now produces five grayscale outputs, including `output/sharpened/`.
- **Independent Verification:** Extended `tests/validate_output.py` to validate sharpened outputs against a NumPy reference.
- **Reproducible Dataset:** Included `scripts/download_dataset.py` and 1,000 deterministic 32×32 RGB PNGs in `dataset/images/`.
- **Automation & Benchmarking:** Added `run.sh`, `scripts/benchmark.py`, and `scripts/visualize_results.py` to record real GPU timings and charts.
