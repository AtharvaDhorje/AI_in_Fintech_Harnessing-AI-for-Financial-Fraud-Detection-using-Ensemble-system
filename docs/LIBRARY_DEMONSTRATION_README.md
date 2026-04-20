# Library Demonstration Guide

This guide explains how to use `src/library_demonstration.py` to validate the full fraud detection framework built under `src/fraud_detection`.

## What this script does

`src/library_demonstration.py` is a comprehensive end-to-end showcase. It runs the following stages in sequence:

1. Core setup (`ConfigParser`, `LoggerManager`)
2. Data ingestion and EDA
3. Feature engineering and preprocessing
4. Imbalance handling and ensemble training
5. Evaluation and business-threshold optimization
6. Explainability setup
7. Artifact serialization
8. API-style prediction demo
9. Drift detection
10. Plot generation

The script prints a final summary and exits with status `0` when all modules work correctly.

## Prerequisites

- Dataset at `data/creditcard.csv`
- Config at `config/settings.yaml`
- Dependencies installed from `requirements.txt`

## Run the demonstration

From project root:

```bash
python src/library_demonstration.py
```

## Generated outputs

When successful, the script writes:

- Serialized artifacts to `models/`
- Visualization images to `outputs/demo_output/`
- Log records to `logs/fraud_detection.log`

## Common checks

- If config is missing: verify `config/settings.yaml` exists.
- If dataset is missing: verify `data/creditcard.csv` exists.
- If artifacts are not saved: verify write permissions for `models/`.

## Relationship to other entrypoints

- `src/run_pipeline.py`: production-style single-pipeline execution.
- `src/demo.py`: thin wrapper that calls `run_pipeline()`.
- `src/app.py`: Streamlit demo app that loads latest model/scaler in `models/`.
