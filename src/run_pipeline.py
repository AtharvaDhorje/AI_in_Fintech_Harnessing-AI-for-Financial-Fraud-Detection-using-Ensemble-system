from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fraud_detection.core.config_parser import ConfigParser
from fraud_detection.data.eda import EDAAnalyzer
from fraud_detection.data.feature_engineering import FeatureEngineer
from fraud_detection.data.ingestion import DataIngestor
from fraud_detection.data.preprocessing import DataPreprocessor
from fraud_detection.deployment.serialization import ModelRegistry
from fraud_detection.evaluation.cost_optimization import BusinessCostOptimizer
from fraud_detection.evaluation.explainability import XAIExplainer
from fraud_detection.evaluation.metrics import Evaluator
from fraud_detection.modeling.ensemble import EnsembleClassifier
from fraud_detection.modeling.imbalance import ImbalanceHandler
from fraud_detection.monitoring.drift_detection import DataDriftDetector
from fraud_detection.visualization import Visualizer


def run_pipeline(config_path: str = "config/settings.yaml") -> dict[str, Any]:
    config = ConfigParser(str(PROJECT_ROOT / config_path))
    output_dir = PROJECT_ROOT / str(config.get("visualization_dir", "outputs/image_output_results"))
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1: Load data")
    data_path = Path(config.get_data_path())
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    ingestor = DataIngestor(str(data_path))
    df = ingestor.get_data()
    print(f"  Loaded dataset with {len(df)} rows and {len(df.columns)} columns")

    print("Step 2: Explore data")
    eda = EDAAnalyzer(df)
    print("  Class balance:")
    print(eda.class_distribution())
    print("  Missing values:")
    print(eda.missing_value_report().head())

    visualizer = Visualizer(str(output_dir))
    visualizer.plot_class_distribution(df, target_column="Class")
    visualizer.plot_amount_distribution(df)
    visualizer.plot_correlation_matrix(df.select_dtypes(include=["number"]))
    visualizer.plot_missing_values(df)
    print(f"  Visualization images saved to {output_dir}")

    print("Step 3: Generate new fraud features")
    feature_engineer = FeatureEngineer(df)
    engineered_df = feature_engineer.bin_amount()
    engineered_df = feature_engineer.add_cyclic_time_features()
    print(f"  Engineered {len(engineered_df.columns) - len(df.columns)} new features")

    print("Step 4: Preprocess and split")
    preprocessor = DataPreprocessor(test_size=float(config.get("test_size", 0.2)), random_state=config.get_random_state())
    split_result = preprocessor.split(engineered_df)
    X_train_scaled, X_test_scaled = preprocessor.scale(split_result.X_train, split_result.X_test)
    print(f"  Split into {len(X_train_scaled)} train rows and {len(X_test_scaled)} test rows")

    print("Step 5: Balance classes")
    imbalance_handler = ImbalanceHandler(random_state=config.get_random_state())
    X_train_balanced, y_train_balanced = imbalance_handler.fit_resample(X_train_scaled, split_result.y_train)
    print(f"  Balanced training set size: {len(X_train_balanced)}")

    print("Step 6: Train the ensemble")
    ensemble = EnsembleClassifier(random_state=config.get_random_state())
    ensemble.train(X_train_balanced, y_train_balanced)
    print("  Ensemble model training completed")

    print("Step 7: Evaluate performance")
    y_pred = ensemble.predict(X_test_scaled)
    y_prob = ensemble.predict_proba(X_test_scaled)[:, 1]
    evaluator = Evaluator()
    metrics = evaluator.compute_metrics(split_result.y_test.to_numpy(), y_pred, y_prob)
    print("  ROC AUC:", metrics["roc_auc"])
    print("  PR AUC:", metrics["pr_auc"])
    print("  F1 score:", metrics["f1_score"])

    visualizer.plot_confusion_matrix(split_result.y_test.to_numpy(), y_pred)
    visualizer.plot_roc_curve(split_result.y_test.to_numpy(), y_prob)
    visualizer.plot_precision_recall_curve(split_result.y_test.to_numpy(), y_prob)
    visualizer.plot_feature_importances(ensemble.model, X_train_scaled.columns.tolist())
    print("  Evaluation plots saved")

    print("Step 8: Explain model decisions with SHAP")
    explainer = XAIExplainer(ensemble.model, feature_names=X_train_scaled.columns.tolist())
    shap_path = output_dir / Path(str(config.get("shap_summary_path", "shap_summary.png"))).name
    print("  Sampling training data for SHAP summary plot to keep execution responsive...")
    explainer.summary_plot(X_train_scaled, save_path=str(shap_path), sample_size=2000)
    print(f"  SHAP summary saved to {shap_path}")

    print("Step 9: Optimize business threshold")
    optimizer = BusinessCostOptimizer(
        false_positive_cost=float(config.get("false_positive_cost", 1.0)),
        false_negative_cost=float(config.get("false_negative_cost", 10.0)),
    )
    threshold_details = optimizer.compute_threshold(split_result.y_test.to_numpy(), y_prob)
    print(f"  Best threshold: {threshold_details['best_threshold']:.3f}")
    print(f"  Minimum business cost: {threshold_details['lowest_cost']:.3f}")

    print("Step 10: Detect data drift")
    drift_detector = DataDriftDetector(X_train_scaled)
    drift_report = drift_detector.detect_drift(X_test_scaled, significance_level=float(config.get("drift_significance", 0.05)))
    drift_summary = {k: v for k, v in drift_report.items() if v}
    print(f"  Drift detected for features: {list(drift_summary.keys())}")

    print("Step 11: Save pipeline artifacts")
    registry = ModelRegistry(str(PROJECT_ROOT / str(config.get("model_registry_dir", "models"))))
    model_path = registry.save_artifact(ensemble.model, str(config.get("model_name", "fraud_ensemble")))
    scaler_path = registry.save_artifact(preprocessor.scaler, str(config.get("scaler_name", "fraud_scaler")))
    print(f"  Model saved to {model_path}")
    print(f"  Scaler saved to {scaler_path}")

    print("Pipeline execution completed successfully.")

    return {
        "metrics": metrics,
        "threshold_details": threshold_details,
        "drift_report": drift_report,
        "artifact_paths": {
            "model": model_path,
            "scaler": scaler_path,
        },
        "output_directory": str(output_dir),
    }


if __name__ == "__main__":
    run_pipeline()
