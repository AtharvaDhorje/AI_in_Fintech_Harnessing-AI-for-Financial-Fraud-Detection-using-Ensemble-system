from __future__ import annotations

from typing import Any

from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import VotingClassifier

from .ensemble import EnsembleClassifier


class HyperparameterTuner:
    """Optimize ensemble hyperparameters using randomized search."""

    def __init__(self, model: EnsembleClassifier, n_iter: int = 20, cv: int = 3, random_state: int = 42) -> None:
        self.model = model
        self.n_iter = n_iter
        self.cv = cv
        self.random_state = random_state
        self.search: RandomizedSearchCV | None = None

    def tune(self, X_train: Any, y_train: Any, param_distributions: dict[str, list[Any]]) -> dict[str, Any]:
        """Tune the ensemble hyperparameters and update the model with the best estimator."""
        if self.model.model is not None:
            raise ValueError("The ensemble must not be trained before tuning.")

        base_estimator = self._build_search_estimator()
        self.search = RandomizedSearchCV(
            estimator=base_estimator,
            param_distributions=param_distributions,
            n_iter=self.n_iter,
            cv=self.cv,
            scoring="roc_auc",
            random_state=self.random_state,
            n_jobs=-1,
            verbose=1,
        )
        self.search.fit(X_train, y_train)
        self.model.model = self.search.best_estimator_
        return self.search.best_params_

    def _build_search_estimator(self) -> VotingClassifier:
        """Build an untrained voting classifier for randomized search."""
        self.model.model = self.model._initialize_voting_classifier()
        return self.model.model
