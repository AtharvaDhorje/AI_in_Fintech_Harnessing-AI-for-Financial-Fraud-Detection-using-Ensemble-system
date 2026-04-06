# FinTech Fraud Detection

A modular, object-oriented fraud detection framework built with Python 3.10+.

This repository contains a production-style package under `src/fraud_detection` with clearly separated modules for:

- `core`: logging and configuration
- `data`: ingestion, EDA, preprocessing, and feature engineering
- `modeling`: imbalance handling, ensemble modeling, hyperparameter tuning, and anomaly detection
- `evaluation`: performance metrics, explainability, and business cost optimization
- `monitoring`: drift detection
- `deployment`: model serialization, API serving, transaction simulation, and streaming

A root-level `demo.py` script demonstrates one end-to-end usage pattern.

## Folder structure

```text
creditcard.csv
README.md
requirements.txt
settings.yaml
pyproject.toml
image_output_results/
run_pipeline.py
src/
  fraud_detection/
    __init__.py
    core/
    data/
    modeling/
    evaluation/
    monitoring/
    deployment/
    visualization.py
    pipeline.py
demo.py
```

## Getting started

1. Create a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Install the package in editable mode:

```bash
pip install -e .
```

## Running the demo

From the project root:

```bash
python run_pipeline.py
```

This will:

- load `creditcard.csv`
- perform EDA and save chart images to `image_output_results/`
- engineer features
- split and scale data
- balance the training set with SMOTE
- train the ensemble model
- evaluate performance and save ROC, PR, confusion matrix, and feature importance plots
- explain predictions with SHAP and save the summary image
- compute a business threshold
- detect drift on the test batch
- serialize the model and scaler

You can still run the compatibility demo entrypoint:

```bash
python demo.py
```

## Using the package as a module

Any new user (or professor) can import classes directly:

```python
from fraud_detection.data.ingestion import DataIngestor
from fraud_detection.modeling.ensemble import EnsembleClassifier
from fraud_detection.evaluation.metrics import Evaluator
```

Then instantiate:

```python
ingestor = DataIngestor("creditcard.csv")
df = ingestor.get_data()
```

## Running the API

To serve predictions via FastAPI:

```bash
uvicorn fraud_detection.deployment.api:app --reload
```

Then send POST requests to `/predict`.

## Configuration

A sample `settings.yaml` file is included for easy configuration of data paths, model hyperparameters, and thresholds.

## Notes

- Keep `creditcard.csv` in the project root.
- Use the package import path `fraud_detection.*` after installing with `pip install -e .`.
- This package is designed to be modular and easy to extend for enterprise-grade use.
