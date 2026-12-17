# Harnessing AI for Fraud Detection using Ensemble Models

This repository is organized to keep source code, documentation, generated artifacts, and configuration clearly separated.
###This modular ensemble ML framework for financial fraud detection integrates preprocessing, imbalance handling, and multiple classifiers. It delivers improved performance, reproducible experimentation, and model explainability through a structured pipeline that executes directly on local systems.
## Project layout


```text
fintech project/
|-- src/                      # Application entrypoints and fraud_detection package
|-- data/                     # Raw input datasets
|-- config/                   # YAML configuration files
|-- docs/                     # Documentation, report, and license files
|-- models/                   # Trained model/scaler artifacts (.joblib)
|-- outputs/                  # Generated plots and text outputs
|   |-- demo_output/
|   |-- image_output_results/
|   `-- text_reports/
|-- errors/                   # Captured stderr logs
|-- logs/                     # Runtime application logs
|-- tests/                    # Test and validation scripts
|-- pyproject.toml            # Python project metadata
`-- requirements.txt          # Dependency list
```

## Quick start

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run

```bash
python src/run_pipeline.py
```

Alternative demo:

```bash
python src/demo.py
```
