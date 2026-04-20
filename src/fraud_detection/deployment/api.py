from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..data.feature_engineering import FeatureEngineer
from .serialization import ModelRegistry


class TransactionPayload(BaseModel):
    Time: float = Field(..., description="Seconds since first transaction")
    Amount: float = Field(..., description="Transaction amount")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float


class FraudDetectionAPI:
    """API class for fraud detection predictions."""

    def __init__(self, model_path: str, scaler_path: str, threshold: float = 0.5) -> None:
        self.registry = ModelRegistry()
        self.model = self.registry.load_artifact(model_path)
        self.scaler = self.registry.load_artifact(scaler_path)
        self.threshold = threshold

    def predict(self, transaction: dict[str, float]) -> dict[str, Any]:
        """Predict fraud probability for a single transaction."""
        try:
            df = pd.DataFrame([transaction])
            feature_engineer = FeatureEngineer(df)
            df = feature_engineer.bin_amount()
            df = feature_engineer.add_cyclic_time_features()

            scaled_features = df.copy()
            scaled_features[["Time", "Amount"]] = self.scaler.transform(df[["Time", "Amount"]])

            # Keep feature names/order to avoid sklearn warnings and mismatch risks.
            model_feature_names = getattr(self.model, "feature_names_in_", None)
            if model_feature_names is not None:
                final_features = scaled_features.reindex(columns=list(model_feature_names), fill_value=0.0)
            else:
                final_features = scaled_features

            probabilities = self.model.predict_proba(final_features)[0]
            prediction = int(probabilities[1] >= self.threshold)

            return {
                "prediction": prediction,
                "fraud_probability": float(probabilities[1]),
                "is_fraud": bool(prediction),
                "prediction_timestamp": "2026-04-06T17:00:00Z"  # Mock timestamp
            }
        except Exception as exc:
            raise RuntimeError(f"Prediction failed: {exc}") from exc


app = FastAPI(title="Fraud Detection Serving API")
registry = ModelRegistry()
model: object | None = None


def _find_latest_model() -> str:
    model_files = sorted(registry.registry_dir.glob("*.joblib"))
    if not model_files:
        raise FileNotFoundError("No serialized model artifacts were found.")
    return str(model_files[-1])


@app.on_event("startup")
async def load_artifacts() -> None:
    global model
    try:
        model_path = _find_latest_model()
        model = registry.load_artifact(model_path)
    except FileNotFoundError as exc:
        raise RuntimeError("Failed to load model artifact during startup.") from exc


@app.post("/predict")
async def predict_transaction(payload: TransactionPayload) -> dict[str, object]:
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")

    transaction_dict = payload.dict()
    try:
        feature_vector = [transaction_dict[key] for key in TransactionPayload.__fields__]
        probabilities = model.predict_proba([feature_vector])[0]
        prediction = int(model.predict([feature_vector])[0])
        return {
            "prediction": prediction,
            "probability": float(probabilities[1]),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
