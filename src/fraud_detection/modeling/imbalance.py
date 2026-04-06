from __future__ import annotations

from typing import Tuple

import pandas as pd
from imblearn.over_sampling import SMOTE


class ImbalanceHandler:
    """Handle training data imbalance using SMOTE oversampling."""

    def __init__(self, random_state: int = 42, k_neighbors: int = 5) -> None:
        self.random_state = random_state
        self.k_neighbors = k_neighbors
        self.sampler = SMOTE(random_state=self.random_state, k_neighbors=self.k_neighbors)

    def fit_resample(self, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply SMOTE only to the training dataset to prevent leakage."""
        if X_train.empty or y_train.empty:
            raise ValueError("Training features and labels must not be empty.")

        X_resampled, y_resampled = self.sampler.fit_resample(X_train, y_train)
        return pd.DataFrame(X_resampled, columns=X_train.columns), pd.Series(y_resampled, name=y_train.name)
