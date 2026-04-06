from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.ensemble import IsolationForest


class UnsupervisedAnomalyDetector:
    """Detect novel fraud patterns with an unsupervised anomaly detector."""

    def __init__(self, contamination: float = 0.01, random_state: int = 42) -> None:
        self.contamination = contamination
        self.random_state = random_state
        self.detector = IsolationForest(contamination=self.contamination, random_state=self.random_state)
        self.is_trained = False

    def fit(self, X_train: Any) -> None:
        if getattr(X_train, "shape", (0, 0))[0] == 0:
            raise ValueError("Training features must not be empty.")

        self.detector.fit(X_train)
        self.is_trained = True

    def predict(self, X: Any) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Anomaly detector must be trained before prediction.")
        return self.detector.predict(X)

    def decision_function(self, X: Any) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Anomaly detector must be trained before prediction.")
        return self.detector.decision_function(X)
