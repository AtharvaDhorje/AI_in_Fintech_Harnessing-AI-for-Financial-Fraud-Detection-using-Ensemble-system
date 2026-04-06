from __future__ import annotations

import pandas as pd


class EDAAnalyzer:
    """Perform exploratory data analysis on fraud detection data."""

    def __init__(self, data_frame: pd.DataFrame) -> None:
        self.data_frame = data_frame.copy()

    def summary_statistics(self) -> pd.DataFrame:
        """Return descriptive statistics for numeric features."""
        return self.data_frame.describe(include="all")

    def class_distribution(self) -> pd.DataFrame:
        """Return the distribution of the target class labels."""
        if "Class" not in self.data_frame.columns:
            raise ValueError("Target column 'Class' is missing from the dataset.")

        return self.data_frame["Class"].value_counts(normalize=True).rename("proportion").to_frame()

    def missing_value_report(self) -> pd.DataFrame:
        """Return missing value counts and percentages for each column."""
        counts = self.data_frame.isna().sum()
        proportions = counts / len(self.data_frame)
        return pd.DataFrame({"missing_count": counts, "missing_ratio": proportions})
