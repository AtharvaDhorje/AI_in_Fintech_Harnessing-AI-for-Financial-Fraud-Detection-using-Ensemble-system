from __future__ import annotations

from typing import Any

import pandas as pd


class TransactionSimulator:
    """Simulate a single transaction being scored by the deployed model."""

    def __init__(self, model: Any, preprocessor: Any) -> None:
        self.model = model
        self.preprocessor = preprocessor

    def score_transaction(self, transaction: dict[str, float]) -> dict[str, Any]:
        if self.model is None or self.preprocessor is None:
            raise ValueError("Both model and preprocessor must be loaded before scoring.")

        transaction_df = pd.DataFrame([transaction])
        try:
            X_scaled, _ = self.preprocessor.scale(transaction_df, transaction_df)
        except Exception:
            X_scaled = transaction_df

        prediction = int(self.model.predict(X_scaled)[0])
        probability = float(self.model.predict_proba(X_scaled)[0][1])
        return {"prediction": prediction, "probability": probability}
