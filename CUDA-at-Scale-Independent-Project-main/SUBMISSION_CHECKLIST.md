# Submission & Verification Checklist

## 1. Repository Setup
- [x] Public GitHub repository: `https://github.com/sibhiraaj2108/CUDA-Batch-Image-Processing.git`
- [x] Source code (`src/`), `Makefile`, `run.sh`, Python scripts, tests, and `README.md` committed.

## 2. GPU Execution Evidence
- [ ] Run `bash run.sh` on a CUDA-enabled NVIDIA GPU.
- [ ] Verify `results/nvidia_smi.txt`, `results/cuda_version.txt`, and `results/execution_log.txt` are generated.
- [ ] Confirm `results/validation.txt` reports **0 mismatches** across all 5,000 output images.
- [ ] Commit `results/performance_results.csv` and generated charts (`results/*.png`).

## 3. Presentation
- [ ] Record a 5–10 minute walkthrough using `PRESENTATION_SCRIPT.md`.
- [ ] Include the repository URL and recording link in the final submission.
