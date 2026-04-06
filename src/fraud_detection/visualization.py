from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve


class Visualizer:
    """Save standard fraud detection visualizations to disk."""

    def __init__(self, output_dir: str = "image_output_results") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _save_figure(self, figure: plt.Figure, filename: str) -> Path:
        destination = self.output_dir / filename
        figure.tight_layout()
        figure.savefig(destination, dpi=300, bbox_inches="tight")
        plt.close(figure)
        return destination

    def plot_class_distribution(self, data_frame: pd.DataFrame, target_column: str = "Class") -> Path:
        counts = data_frame[target_column].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        counts.plot(kind="bar", ax=ax, color=["#4c72b0", "#55a868"])
        ax.set_title("Class Distribution")
        ax.set_xlabel(target_column)
        ax.set_ylabel("Count")
        return self._save_figure(fig, "class_distribution.png")

    def plot_amount_distribution(self, data_frame: pd.DataFrame) -> Path:
        fig, ax = plt.subplots(figsize=(8, 5))
        data_frame["Amount"].clip(upper=500).hist(bins=60, ax=ax, color="#4c72b0")
        ax.set_title("Transaction Amount Distribution (capped at 500)")
        ax.set_xlabel("Amount")
        ax.set_ylabel("Frequency")
        return self._save_figure(fig, "amount_distribution.png")

    def plot_correlation_matrix(self, data_frame: pd.DataFrame) -> Path:
        correlation = data_frame.corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        cax = ax.matshow(correlation, cmap="coolwarm")
        fig.colorbar(cax)
        ax.set_xticks(range(len(correlation.columns)))
        ax.set_yticks(range(len(correlation.columns)))
        ax.set_xticklabels(correlation.columns, rotation=90, fontsize=8)
        ax.set_yticklabels(correlation.columns, fontsize=8)
        ax.set_title("Feature Correlation Matrix", pad=20)
        return self._save_figure(fig, "correlation_matrix.png")

    def plot_missing_values(self, data_frame: pd.DataFrame) -> Path:
        missing_counts = data_frame.isna().sum()
        if missing_counts.sum() == 0:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.text(0.5, 0.5, "No missing values detected", ha="center", va="center", fontsize=12)
            ax.axis("off")
            return self._save_figure(fig, "missing_values.png")

        fig, ax = plt.subplots(figsize=(8, 4))
        missing_counts[missing_counts > 0].sort_values(ascending=False).plot.bar(ax=ax, color="#dd8452")
        ax.set_title("Missing Value Counts")
        ax.set_ylabel("Missing values")
        ax.set_xlabel("Feature")
        return self._save_figure(fig, "missing_values.png")

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> Path:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        cax = ax.matshow(cm, cmap="Blues")
        fig.colorbar(cax)
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, int(value), ha="center", va="center", color="black")
        return self._save_figure(fig, "confusion_matrix.png")

    def plot_roc_curve(self, y_true: np.ndarray, y_score: np.ndarray) -> Path:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, color="#1f77b4", label=f"ROC AUC = {roc_auc:.3f}")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
        ax.set_title("ROC Curve")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        return self._save_figure(fig, "roc_curve.png")

    def plot_precision_recall_curve(self, y_true: np.ndarray, y_score: np.ndarray) -> Path:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        pr_auc = auc(recall, precision)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(recall, precision, color="#ff7f0e", label=f"PR AUC = {pr_auc:.3f}")
        ax.set_title("Precision-Recall Curve")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left")
        return self._save_figure(fig, "precision_recall_curve.png")

    def plot_feature_importances(self, model: Any, feature_names: list[str]) -> Path:
        if not hasattr(model, "estimators_"):
            raise ValueError("Model does not expose estimators_, cannot plot feature importances.")

        importance_frames = []
        for estimator_entry in model.estimators_:
            if isinstance(estimator_entry, tuple) and len(estimator_entry) >= 2:
                name, estimator = estimator_entry[0], estimator_entry[1]
            else:
                estimator = estimator_entry
                name = getattr(estimator, "__class__", type(estimator)).__name__

            if hasattr(estimator, "feature_importances_"):
                importance_frames.append(
                    pd.DataFrame(
                        {
                            "feature": feature_names,
                            "importance": estimator.feature_importances_,
                            "model": name,
                        }
                    )
                )

        if not importance_frames:
            raise ValueError("No feature importances found in ensemble estimators.")

        importance_df = pd.concat(importance_frames, ignore_index=True)
        importance_df = importance_df.sort_values("importance", ascending=False).head(30)

        fig, ax = plt.subplots(figsize=(10, 7))
        for model_name, group in importance_df.groupby("model"):
            ax.plot(
                group["feature"],
                group["importance"],
                marker="o",
                label=model_name,
            )
        ax.set_title("Top Feature Importances by Ensembled Tree Models")
        ax.set_xlabel("Feature")
        ax.set_ylabel("Importance")
        ax.set_xticks(range(len(importance_df["feature"])))
        ax.set_xticklabels(importance_df["feature"], rotation=90, fontsize=8)
        ax.legend()
        return self._save_figure(fig, "feature_importances.png")
