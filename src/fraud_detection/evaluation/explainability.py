from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import shap


class XAIExplainer:
    """Explain tree ensemble decisions using SHAP values."""

    def __init__(self, model: Any, feature_names: list[str] | None = None) -> None:
        self.model = self._resolve_model(model)
        self.feature_names = feature_names
        self.explainer = shap.TreeExplainer(self.model)

    def _resolve_model(self, model: Any) -> Any:
        if hasattr(model, "estimators_"):
            for estimator_entry in model.estimators_:
                estimator = estimator_entry[1] if isinstance(estimator_entry, tuple) and len(estimator_entry) >= 2 else estimator_entry
                if hasattr(estimator, "feature_importances_"):
                    return estimator
        return model

    def summary_plot(self, X: Any, save_path: str | None = None, sample_size: int = 2000) -> None:
        if hasattr(X, "shape") and X.shape[0] > sample_size:
            X = X.sample(n=sample_size, random_state=42)

        shap_values = self.explainer.shap_values(X)
        plt.figure(figsize=(10, 7))
        shap.summary_plot(shap_values, X, feature_names=self.feature_names, show=False)
        plt.tight_layout()

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
