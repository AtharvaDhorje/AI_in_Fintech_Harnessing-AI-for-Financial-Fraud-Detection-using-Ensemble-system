# Harnessing AI for Fraud Detection using Ensemble Models

This project provides a modular fraud detection system built with Python and ensemble learning methods.

## Updated structure

```text
fintech project/
|-- src/
|   |-- app.py
|   |-- demo.py
|   |-- run_pipeline.py
|   |-- library_demonstration.py
|   `-- fraud_detection/
|-- data/
|-- config/
|-- docs/
|-- models/
|-- outputs/
|-- errors/
|-- logs/
`-- tests/
```

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run pipeline

```bash
python src/run_pipeline.py
```

## Run demo

```bash
python src/demo.py
```

## Serve API

```bash
uvicorn fraud_detection.deployment.api:app --reload
```
