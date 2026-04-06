from __future__ import annotations

import numpy as np
import pandas as pd


class FeatureEngineer:
    """Generate derived features for credit card fraud detection."""

    def __init__(self, data_frame: pd.DataFrame) -> None:
        self.data_frame = data_frame.copy()

    def bin_amount(self, bins: list[float] | None = None) -> pd.DataFrame:
        """Create a binned amount feature to capture transaction magnitude."""
        if bins is None:
            max_amount = float(self.data_frame["Amount"].max())
            bins = [0, 50, 100, 500, 1000, 5000, max(max_amount, 5001)]  # Ensure max is at least 5001

        self.data_frame["AmountBin"] = pd.cut(self.data_frame["Amount"], bins=bins, labels=False, include_lowest=True)
        return self.data_frame

    def add_cyclic_time_features(self) -> pd.DataFrame:
        """Extract cyclic time-of-day features from the Time column."""
        if "Time" not in self.data_frame.columns:
            raise ValueError("Column 'Time' is missing for cyclic feature extraction.")

        seconds_in_day = 24 * 60 * 60
        self.data_frame["TimeSin"] = self.data_frame["Time"].apply(
            lambda x: np.sin(2 * np.pi * (x % seconds_in_day) / seconds_in_day)
        )
        self.data_frame["TimeCos"] = self.data_frame["Time"].apply(
            lambda x: np.cos(2 * np.pi * (x % seconds_in_day) / seconds_in_day)
        )
        return self.data_frame
