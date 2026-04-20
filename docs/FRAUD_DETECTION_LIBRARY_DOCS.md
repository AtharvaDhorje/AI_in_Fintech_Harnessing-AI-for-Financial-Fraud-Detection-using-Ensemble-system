# Fraud Detection Library Documentation

This is the consolidated technical reference for the fraud detection framework under `src/`.

## Architecture overview

The project is organized into:

- **Entry scripts** in `src/` for pipeline, demonstration, and app usage
- **Framework package** in `src/fraud_detection/` with modular domains:
  - `core`
  - `data`
  - `modeling`
  - `evaluation`
  - `monitoring`
  - `deployment`

## How to use the library

Typical usage flow:

1. Parse configuration
2. Ingest and validate data
3. Run EDA and feature engineering
4. Split and scale data
5. Handle class imbalance
6. Train ensemble model
7. Evaluate metrics and optimize threshold
8. Explain predictions
9. Detect drift
10. Save model/scaler artifacts

You can run this flow via:

```bash
python src/run_pipeline.py
```

## Python file reference

### Top-level source files (`src/`)

- `src/__init__.py`  
  Top-level package marker for project source layout.

- `src/run_pipeline.py`  
  Main executable pipeline orchestration script using framework modules and config from `config/settings.yaml`.

- `src/demo.py`  
  Minimal runner that imports and executes `run_pipeline()`.

- `src/library_demonstration.py`  
  Comprehensive demonstration script that exercises nearly every module and verifies end-to-end behavior.

- `src/app.py`  
  CLI scoring utility for loading transaction CSV files and producing fraud predictions using latest artifacts in `models/`.

### Core (`src/fraud_detection/core`)

- `src/fraud_detection/core/__init__.py`  
  Core package initializer.

- `src/fraud_detection/core/config_parser.py`  
  YAML config loader with helpers for generic key access, dataset path, and random state.

- `src/fraud_detection/core/logger.py`  
  Logger manager with console + rotating file handlers (`logs/fraud_detection.log`).

### Data (`src/fraud_detection/data`)

- `src/fraud_detection/data/__init__.py`  
  Data package initializer.

- `src/fraud_detection/data/ingestion.py`  
  CSV loading + schema validation (`Time`, `Amount`, `Class` required).

- `src/fraud_detection/data/eda.py`  
  EDA utilities: summary statistics, class distribution, missing-value report.

- `src/fraud_detection/data/feature_engineering.py`  
  Feature generation: binned transaction amount and cyclic time features (`TimeSin`, `TimeCos`).

- `src/fraud_detection/data/preprocessing.py`  
  Train-test split and robust scaling for numeric columns (`Time`, `Amount`).

### Modeling (`src/fraud_detection/modeling`)

- `src/fraud_detection/modeling/__init__.py`  
  Modeling package initializer.

- `src/fraud_detection/modeling/base_model.py`  
  Abstract model interface defining `train`, `predict`, `predict_proba`, and `save`.

- `src/fraud_detection/modeling/ensemble.py`  
  Soft-voting ensemble (RandomForest + XGBoost) with training/prediction utilities.

- `src/fraud_detection/modeling/imbalance.py`  
  SMOTE-based class imbalance handler for training data.

- `src/fraud_detection/modeling/tuning.py`  
  Randomized search hyperparameter tuner for the ensemble pipeline.

- `src/fraud_detection/modeling/anomaly.py`  
  IsolationForest-based unsupervised anomaly detector for novel fraud patterns.

### Evaluation (`src/fraud_detection/evaluation`)

- `src/fraud_detection/evaluation/__init__.py`  
  Evaluation package initializer.

- `src/fraud_detection/evaluation/metrics.py`  
  Core performance metrics: classification report, confusion matrix, ROC AUC, PR AUC, F1.

- `src/fraud_detection/evaluation/cost_optimization.py`  
  Business-cost threshold optimization using configurable FP/FN penalties.

- `src/fraud_detection/evaluation/explainability.py`  
  SHAP-based explainability helper for tree models with optional saved summary plot.

### Monitoring (`src/fraud_detection/monitoring`)

- `src/fraud_detection/monitoring/__init__.py`  
  Monitoring package initializer.

- `src/fraud_detection/monitoring/drift_detection.py`  
  Kolmogorov-Smirnov test based feature-wise drift detection against baseline data.

### Deployment (`src/fraud_detection/deployment`)

- `src/fraud_detection/deployment/__init__.py`  
  Deployment package initializer.

- `src/fraud_detection/deployment/serialization.py`  
  Joblib artifact save/load registry with timestamped versioning (default directory: `models/`).

- `src/fraud_detection/deployment/api.py`  
  FastAPI payload schema + prediction endpoints and `FraudDetectionAPI` class for programmatic scoring.

- `src/fraud_detection/deployment/simulator.py`  
  Single-transaction simulation helper that scores one transaction dictionary.

- `src/fraud_detection/deployment/streaming_agent.py`  
  Async streaming scaffold for continuously scoring generated transaction events.

### Package façade and visualization

- `src/fraud_detection/__init__.py`  
  Framework package initializer.

- `src/fraud_detection/pipeline.py`  
  `FraudDetectionPipeline` façade class that orchestrates config-to-artifact execution in one object.

- `src/fraud_detection/visualization.py`  
  Plotting utilities for class balance, amount distribution, correlations, missing values, confusion matrix, ROC/PR, and feature importances.

### Test utility

- `tests/temp_syntax_check.py`  
  Utility script that compiles all Python files under `src/` to catch syntax errors quickly.

## Recommended execution order

1. `python src/run_pipeline.py`
2. `python src/library_demonstration.py`
3. `python src/app.py --input data/creditcard.csv --output outputs/predictions/predictions.csv` (optional batch scoring)

## Notes on warnings

- The earlier sklearn warning about invalid feature names during API scoring is resolved by preserving feature names/order before `predict_proba`.
- Demonstration console output is ASCII-safe for Windows shells.
