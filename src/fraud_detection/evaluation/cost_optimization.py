from __future__ import annotations

import numpy as np


class BusinessCostOptimizer:
    """Optimize classification threshold based on business penalty costs."""

    def __init__(self, false_positive_cost: float = 1.0, false_negative_cost: float = 10.0) -> None:
        self.false_positive_cost = false_positive_cost
        self.false_negative_cost = false_negative_cost

    def compute_threshold(self, y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray | None = None) -> dict[str, float]:
        if thresholds is None:
            thresholds = np.linspace(0.0, 1.0, 101)

        best_threshold = 0.5
        lowest_cost = float("inf")

        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)
            fp = int(((y_pred == 1) & (y_true == 0)).sum())
            fn = int(((y_pred == 0) & (y_true == 1)).sum())
            cost = fp * self.false_positive_cost + fn * self.false_negative_cost
            if cost < lowest_cost:
                lowest_cost = cost
                best_threshold = threshold

        return {
            "best_threshold": float(best_threshold),
            "lowest_cost": float(lowest_cost),
        }
