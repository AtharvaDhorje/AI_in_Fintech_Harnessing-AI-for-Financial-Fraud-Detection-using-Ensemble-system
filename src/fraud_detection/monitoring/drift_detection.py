from __future__ import annotations

from typing import Any

from scipy.stats import ks_2samp


class DataDriftDetector:
    """Detect data drift by comparing batch distributions to training baseline."""

    def __init__(self, baseline_data: Any) -> None:
        self.baseline_data = baseline_data

    def compare_feature(self, feature_name: str, incoming_data: Any) -> dict[str, float]:
        if feature_name not in self.baseline_data.columns or feature_name not in incoming_data.columns:
            raise ValueError(f"Feature '{feature_name}' does not exist in baseline or incoming data.")

        baseline_values = self.baseline_data[feature_name].dropna()
        incoming_values = incoming_data[feature_name].dropna()

        statistic, p_value = ks_2samp(baseline_values, incoming_values)
        return {"statistic": float(statistic), "p_value": float(p_value)}

    def detect_drift(self, incoming_batch: Any, significance_level: float = 0.05) -> dict[str, bool]:
        drift_report: dict[str, bool] = {}
        for feature in self.baseline_data.columns:
            if feature not in incoming_batch.columns:
                continue
            test_result = self.compare_feature(feature, incoming_batch)
            drift_report[feature] = test_result["p_value"] < significance_level
        return drift_report
