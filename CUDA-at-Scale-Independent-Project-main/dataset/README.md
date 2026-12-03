# Input dataset

`images/` contains 1,000 prepared 32×32 RGB PNG images derived deterministically from the Handwritten Digits dataset bundled with scikit-learn. The source images are 8×8 grayscale digits; the preparation script rescales them, resizes them, and writes RGB PNG files.

Regenerate the same input set from the project root with:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_dataset.py --limit 1000
```

Dataset documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
