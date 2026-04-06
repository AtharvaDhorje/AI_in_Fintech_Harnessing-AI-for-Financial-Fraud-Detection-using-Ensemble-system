from __future__ import annotations

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.base import ClassifierMixin

from .base_model import BaseFraudModel

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


class EnsembleClassifier(BaseFraudModel):
    """A soft-voting ensemble combining tree-based supervised models."""

    def __init__(self, random_state: int = 42, rf_params: dict | None = None, xgb_params: dict | None = None) -> None:
        self.random_state = random_state
        self.rf_params = rf_params or {"n_estimators": 100, "max_depth": 10, "n_jobs": -1}
        self.xgb_params = xgb_params or {"n_estimators": 100, "max_depth": 6, "eval_metric": "logloss"}
        self.model: ClassifierMixin | None = None

    def _initialize_voting_classifier(self) -> VotingClassifier:
        if XGBClassifier is None:
            raise ImportError("XGBoost is required for the ensemble and is not installed.")

        rf = RandomForestClassifier(random_state=self.random_state, **self.rf_params)
        xgb = XGBClassifier(random_state=self.random_state, **self.xgb_params)
        return VotingClassifier(
            estimators=[("rf", rf), ("xgb", xgb)],
            voting="soft",
            n_jobs=-1,
        )

    def train(self, X_train: object, y_train: object) -> None:
        self.model = self._initialize_voting_classifier()
        self.model.fit(X_train, y_train)

    def predict(self, X: object) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: object) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        return self.model.predict_proba(X)

    def save(self, destination: str) -> None:
        if self.model is None:
            raise ValueError("No trained model available to save.")
        joblib.dump(self.model, destination)
