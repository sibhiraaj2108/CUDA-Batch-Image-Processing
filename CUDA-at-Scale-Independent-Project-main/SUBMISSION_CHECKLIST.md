# Capstone Submission Checklist

The course rubric evaluates four areas: code repository (40%), proof of execution (20%), project description (20%), and a 5–10 minute presentation/demonstration (20%).

## Repository
- [ ] Create a public GitHub/GitLab repository.
- [ ] Upload all source files and this README.
- [ ] Keep the Makefile, `run.sh`, Python scripts, tests, and requirements file.
- [ ] Replace any repository URL or personal/course details if your instructor requires them.

## Actual execution evidence
- [ ] Run on a CUDA-enabled NVIDIA GPU.
- [ ] Save build, CUDA version, GPU information, and execution logs under `results/`.
- [ ] Commit the generated performance CSV and validation report.
- [ ] Commit the generated image comparison and performance charts.
- [ ] Confirm the validation report shows zero mismatches.
- [ ] Do not submit estimated, copied, or fabricated benchmark values.

## Description and presentation
- [ ] Explain the purpose, five image operations, CUDA kernels, memory transfers, timing, and correctness checks.
- [ ] Discuss measured results and at least one challenge/lesson learned.
- [ ] Record a 5–10 minute demonstration using `PRESENTATION_SCRIPT.md`.
- [ ] Add the public repository URL and presentation URL to the course submission form.

## Run commands
```bash
python3 -m pip install -r requirements.txt
bash run.sh
python3 scripts/benchmark.py
```

`run.sh` performs dataset preparation, compilation, execution, independent validation, and visualization. The separate benchmark command runs the 100/250/500/1,000-image scalability experiments.
