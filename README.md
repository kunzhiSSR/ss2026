# AMLS 2026 Exercise Solution

## Environment

Install dependencies from `requirements.txt` in a Python virtual environment.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

All training and prediction code is designed for CPU execution.

## Appendix C Timing Reference

The Appendix C timing reference is implemented in:

```bash
appendix_c_timing.py
```

Run it with:

```bash
.venv/bin/python appendix_c_timing.py
```

On the local development machine, the measured result was:

```text
elapsed_seconds=453.744
five_x_budget_seconds=2268.720
```

Therefore, the local 5x training-time budget is approximately `2268.720` seconds.

## Task 1.1: Cleaning and Exploration

Run:

```bash
.venv/bin/python clean.py
```

Outputs:

- `artifacts/task01/class_distribution.csv`
- `artifacts/task01/image_metadata.csv`
- `artifacts/task01/descriptive_stats_by_label.csv`
- `artifacts/task01/possible_shortcut_features.csv`
- `artifacts/task01/decode_failures.csv`
- `artifacts/task01/cleaning_summary.json`
- `artifacts/cleaned/train/manifest.csv`
- `artifacts/cleaned/train/images/`

## Task 1.2: Baseline Modeling

Run:

```bash
.venv/bin/python prepare.py
.venv/bin/python train.py
.venv/bin/python predict.py
```

Prediction output:

```text
artifacts/task02/predictions.csv
```

## Task 1.3: Augmentation-Aware Hybrid Model

Run:

```bash
.venv/bin/python train_augmented.py --timeout_seconds 1800
.venv/bin/python predict_augmented.py
```

Prediction output:

```text
artifacts/task03/predictions.csv
```

The Task 1.3 model uses a hybrid score ensemble combining:

- an engineered-feature `HistGradientBoostingClassifier`
- a stronger CNN trained from scratch on cleaned images with deterministic augmentations

The selected model and validation metrics are written to:

```text
artifacts/task03/training_metrics.json
```
