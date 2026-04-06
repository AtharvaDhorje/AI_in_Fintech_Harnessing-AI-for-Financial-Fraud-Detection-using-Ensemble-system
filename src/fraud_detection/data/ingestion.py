from __future__ import annotations

import pandas as pd
from pathlib import Path


class DataValidationError(Exception):
    """Exception raised when ingested data does not meet schema requirements."""


class DataIngestor:
    """Load and validate CSV fraud detection datasets."""

    REQUIRED_COLUMNS = {"Time", "Amount", "Class"}

    def __init__(self, source_path: str) -> None:
        self.source_path = Path(source_path)
        self.data_frame = self._load_csv()
        self._validate()

    def _load_csv(self) -> pd.DataFrame:
        if not self.source_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.source_path}")

        df = pd.read_csv(self.source_path)
        if df.empty:
            raise DataValidationError("Loaded dataset is empty.")

        return df

    def _validate(self) -> None:
        missing_columns = self.REQUIRED_COLUMNS - set(self.data_frame.columns)
        if missing_columns:
            raise DataValidationError(f"Missing required columns: {sorted(missing_columns)}")

    def get_data(self) -> pd.DataFrame:
        """Return the ingested and validated dataset."""
        return self.data_frame.copy()
