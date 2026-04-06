from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseFraudModel(ABC):
    """Abstract base class for fraud detection models."""

    @abstractmethod
    def train(self, X_train: Any, y_train: Any) -> None:
        """Train the fraud detection model."""

    @abstractmethod
    def predict(self, X: Any) -> Any:
        """Predict class labels for new data."""

    @abstractmethod
    def predict_proba(self, X: Any) -> Any:
        """Predict class probabilities for new data."""

    @abstractmethod
    def save(self, destination: str) -> None:
        """Serialize the trained model to disk."""
