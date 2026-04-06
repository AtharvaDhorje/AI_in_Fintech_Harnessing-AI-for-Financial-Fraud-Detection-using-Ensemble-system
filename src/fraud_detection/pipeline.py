from __future__ import annotations

from pathlib import Path
from typing import Any

from .core.config_parser import ConfigParser
from .core.logger import LoggerManager
from .data.eda import EDAAnalyzer
from .data.feature_engineering import FeatureEngineer
from .data.ingestion import DataIngestor
from .data.preprocessing import DataPreprocessor
from .deployment.serialization import ModelRegistry
from .evaluation.cost_optimization import BusinessCostOptimizer
from .evaluation.explainability import XAIExplainer
from .evaluation.metrics import Evaluator
from .modeling.ensemble import EnsembleClassifier
from .modeling.imbalance import ImbalanceHandler
from .modeling.tuning import HyperparameterTuner
from .modeling.anomaly import UnsupervisedAnomalyDetector
from .monitoring.drift_detection import DataDriftDetector


class FraudDetectionPipeline:
    """Facade orchestrator for the fraud detection model training and deployment workflow."""

    def __init__(self, config_path: str = "settings.yaml") -> None:
        self.config = ConfigParser(config_path)
        self.logger = LoggerManager().get_logger()
        self.registry = ModelRegistry(self.config.get("model_registry_dir", "model_registry"))
        self.data_path = self.config.get_data_path()
        self.visualization_dir = Path(self.config.get("visualization_dir", "image_output_results"))
        self.visualization_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> dict[str, Any]:
        self.logger.info("Starting fraud detection pipeline.")

        data_ingestor = DataIngestor(self.data_path)
        data_frame = data_ingestor.get_data()

        eda = EDAAnalyzer(data_frame)
        self.logger.debug("EDA summary: %s", eda.summary_statistics().to_dict())
        self.logger.debug("Class distribution: %s", eda.class_distribution().to_dict())
        self.logger.debug("Missing values: %s", eda.missing_value_report().to_dict())

        feature_engineer = FeatureEngineer(data_frame)
        engineered_frame = feature_engineer.bin_amount()
        engineered_frame = feature_engineer.add_cyclic_time_features()

        preprocessor = DataPreprocessor(
            test_size=float(self.config.get("test_size", 0.2)),
            random_state=int(self.config.get_random_state()),
        )
        split_result = preprocessor.split(engineered_frame)
        X_train_scaled, X_test_scaled = preprocessor.scale(split_result.X_train, split_result.X_test)

        imbalance_handler = ImbalanceHandler(random_state=self.config.get_random_state())
        X_train_balanced, y_train_balanced = imbalance_handler.fit_resample(X_train_scaled, split_result.y_train)

        ensemble = EnsembleClassifier(random_state=self.config.get_random_state())
        param_distributions = self.config.get("param_distributions", {})
        if param_distributions:
            tuner = HyperparameterTuner(
                ensemble,
                n_iter=int(self.config.get("n_iter", 20)),
                cv=int(self.config.get("cv", 3)),
                random_state=self.config.get_random_state(),
            )
            best_params = tuner.tune(X_train_balanced, y_train_balanced, param_distributions)
            self.logger.info("Hyperparameter tuning completed with best params: %s", best_params)
        else:
            ensemble.train(X_train_balanced, y_train_balanced)

        y_pred = ensemble.predict(X_test_scaled)
        y_prob = ensemble.predict_proba(X_test_scaled)[:, 1]

        evaluator = Evaluator(self.logger)
        metrics = evaluator.compute_metrics(split_result.y_test.to_numpy(), y_pred, y_prob)

        optimizer = BusinessCostOptimizer(
            false_positive_cost=float(self.config.get("false_positive_cost", 1.0)),
            false_negative_cost=float(self.config.get("false_negative_cost", 10.0)),
        )
        threshold_details = optimizer.compute_threshold(split_result.y_test.to_numpy(), y_prob)

        explainer = XAIExplainer(ensemble.model, feature_names=X_train_scaled.columns.tolist())
        shap_path = self.visualization_dir / Path(self.config.get("shap_summary_path", "shap_summary.png")).name
        explainer.summary_plot(X_train_scaled, save_path=str(shap_path))

        anomaly_detector = UnsupervisedAnomalyDetector(
            contamination=float(self.config.get("anomaly_contamination", 0.01)),
            random_state=self.config.get_random_state(),
        )
        anomaly_detector.fit(X_train_balanced)

        drift_detector = DataDriftDetector(X_train_scaled)
        drift_report = drift_detector.detect_drift(X_test_scaled, significance_level=float(self.config.get("drift_significance", 0.05)))

        model_path = self.registry.save_artifact(ensemble.model, self.config.get("model_name", "fraud_ensemble"))
        scaler_path = self.registry.save_artifact(preprocessor.scaler, self.config.get("scaler_name", "fraud_scaler"))

        self.logger.info("Pipeline execution completed. Model saved to %s", model_path)

        return {
            "model_path": model_path,
            "scaler_path": scaler_path,
            "metrics": metrics,
            "threshold_details": threshold_details,
            "drift_report": drift_report,
        }
