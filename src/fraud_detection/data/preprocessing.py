from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


@dataclass
class SplitResult:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


class DataPreprocessor:
    """Preprocess fraud detection data with splitting and scaling."""

    NUMERIC_COLUMNS = ["Time", "Amount"]

    def __init__(self, test_size: float = 0.2, random_state: int = 42) -> None:
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = RobustScaler()

    def split(self, data_frame: pd.DataFrame, target_column: str = "Class") -> SplitResult:
        """Split the dataset into training and test sets."""
        if target_column not in data_frame.columns:
            raise ValueError(f"Target column '{target_column}' is missing.")

        X = data_frame.drop(columns=[target_column])
        y = data_frame[target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        return SplitResult(X_train, X_test, y_train, y_test)

    def scale(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Scale the numeric columns using RobustScaler to reduce outlier influence."""
        if any(col not in X_train.columns for col in self.NUMERIC_COLUMNS):
            raise ValueError(f"Numeric columns missing for scaling: {self.NUMERIC_COLUMNS}")

        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()

        X_train_scaled[self.NUMERIC_COLUMNS] = self.scaler.fit_transform(X_train[self.NUMERIC_COLUMNS])
        X_test_scaled[self.NUMERIC_COLUMNS] = self.scaler.transform(X_test[self.NUMERIC_COLUMNS])

        return X_train_scaled, X_test_scaled
