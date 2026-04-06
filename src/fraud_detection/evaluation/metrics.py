from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


class Evaluator:
    """Evaluate fraud detection model performance with business metrics."""

    def __init__(self, logger: Any | None = None) -> None:
        self.logger = logger

    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float | dict]:
        if len(y_true) == 0:
            raise ValueError("Ground truth labels must not be empty.")

        report = classification_report(y_true, y_pred, output_dict=True)
        confusion = confusion_matrix(y_true, y_pred)
        roc_auc = roc_auc_score(y_true, y_score)
        pr_auc = average_precision_score(y_true, y_score)
        f1 = f1_score(y_true, y_pred)

        results = {
            "classification_report": report,
            "confusion_matrix": confusion.tolist(),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "f1_score": float(f1),
        }

        if self.logger:
            self.logger.info("Evaluation results computed.")
            self.logger.debug("Metrics: %s", results)

        return results
