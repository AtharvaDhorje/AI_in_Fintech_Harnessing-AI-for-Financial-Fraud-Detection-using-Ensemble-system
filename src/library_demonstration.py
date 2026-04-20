#!/usr/bin/env python3
"""
Comprehensive Demonstration of Fraud Detection Library Functionalities

This script demonstrates the working functionality of all modules in the
fraud detection library, showcasing the complete pipeline from data ingestion
to deployment and monitoring.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Add src to path
SRC_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fraud_detection.core.config_parser import ConfigParser
from fraud_detection.core.logger import LoggerManager
from fraud_detection.data.eda import EDAAnalyzer
from fraud_detection.data.feature_engineering import FeatureEngineer
from fraud_detection.data.ingestion import DataIngestor
from fraud_detection.data.preprocessing import DataPreprocessor
from fraud_detection.deployment.serialization import ModelRegistry
from fraud_detection.deployment.api import FraudDetectionAPI
from fraud_detection.evaluation.cost_optimization import BusinessCostOptimizer
from fraud_detection.evaluation.explainability import XAIExplainer
from fraud_detection.evaluation.metrics import Evaluator
from fraud_detection.modeling.ensemble import EnsembleClassifier
from fraud_detection.modeling.imbalance import ImbalanceHandler
from fraud_detection.monitoring.drift_detection import DataDriftDetector
from fraud_detection.visualization import Visualizer


def demonstrate_core_functionality():
    """Demonstrate core configuration and logging functionality."""
    print("=" * 60)
    print("DEMONSTRATING CORE FUNCTIONALITY")
    print("=" * 60)

    # Configuration Parser
    print("\n1. Configuration Parser:")
    config = ConfigParser(str(PROJECT_ROOT / "config/settings.yaml"))
    print(f"   Data path: {config.get_data_path()}")
    print(f"   Random state: {config.get_random_state()}")
    print(f"   Test size: {config.get('test_size', 0.2)}")

    # Logger
    print("\n2. Logger Manager:")
    logger_manager = LoggerManager()
    logger = logger_manager.get_logger()
    logger.info("Logger initialized successfully")
    print("   Logger configured with console and file handlers")


def demonstrate_data_functionality():
    """Demonstrate data ingestion, EDA, and preprocessing."""
    print("\n" + "=" * 60)
    print("DEMONSTRATING DATA FUNCTIONALITY")
    print("=" * 60)

    config = ConfigParser(str(PROJECT_ROOT / "config/settings.yaml"))

    # Data Ingestion
    print("\n1. Data Ingestion:")
    ingestor = DataIngestor(config.get_data_path())
    df = ingestor.get_data()
    print(f"   Loaded dataset: {len(df)} rows, {len(df.columns)} columns")
    print(f"   Columns: {list(df.columns[:5])}...")

    # EDA
    print("\n2. Exploratory Data Analysis:")
    eda = EDAAnalyzer(df)
    class_dist = eda.class_distribution()
    print("   Class distribution:")
    print(f"   {class_dist}")

    missing_report = eda.missing_value_report()
    print(f"   Missing values check: {len(missing_report[missing_report['missing_count'] > 0])} features with missing data")

    # Feature Engineering
    print("\n3. Feature Engineering:")
    feature_engineer = FeatureEngineer(df)
    engineered_df = feature_engineer.bin_amount()
    engineered_df = feature_engineer.add_cyclic_time_features()
    new_features = len(engineered_df.columns) - len(df.columns)
    print(f"   Added {new_features} new features: {list(engineered_df.columns[-new_features:])}")

    # Preprocessing
    print("\n4. Data Preprocessing:")
    preprocessor = DataPreprocessor(test_size=float(config.get("test_size", 0.2)), random_state=config.get_random_state())
    split_result = preprocessor.split(engineered_df)
    X_train_scaled, X_test_scaled = preprocessor.scale(split_result.X_train, split_result.X_test)
    print(f"   Train set: {len(X_train_scaled)} samples")
    print(f"   Test set: {len(X_test_scaled)} samples")
    print(f"   Features after scaling: {X_train_scaled.shape[1]}")

    return df, engineered_df, split_result, X_train_scaled, X_test_scaled, preprocessor


def demonstrate_modeling_functionality(X_train_scaled, y_train, X_test_scaled):
    """Demonstrate modeling capabilities."""
    print("\n" + "=" * 60)
    print("DEMONSTRATING MODELING FUNCTIONALITY")
    print("=" * 60)

    config = ConfigParser(str(PROJECT_ROOT / "config/settings.yaml"))

    # Imbalance Handling
    print("\n1. Class Imbalance Handling:")
    imbalance_handler = ImbalanceHandler(random_state=config.get_random_state())
    X_train_balanced, y_train_balanced = imbalance_handler.fit_resample(X_train_scaled, y_train)
    print(f"   Original training set: {len(X_train_scaled)} samples")
    print(f"   Balanced training set: {len(X_train_balanced)} samples")

    # Ensemble Model
    print("\n2. Ensemble Model Training:")
    ensemble = EnsembleClassifier(random_state=config.get_random_state())
    ensemble.train(X_train_balanced, y_train_balanced)
    print("   Ensemble model trained successfully")

    # Predictions
    print("\n3. Model Predictions:")
    y_pred = ensemble.predict(X_test_scaled)
    y_prob = ensemble.predict_proba(X_test_scaled)[:, 1]
    print(f"   Predictions shape: {y_pred.shape}")
    print(f"   Probabilities shape: {y_prob.shape}")
    print(f"   Mean fraud probability: {float(np.mean(y_prob)):.3f}")

    return ensemble, y_pred, y_prob


def demonstrate_evaluation_functionality(y_test, y_pred, y_prob, ensemble, X_train_scaled):
    """Demonstrate evaluation and explainability."""
    print("\n" + "=" * 60)
    print("DEMONSTRATING EVALUATION FUNCTIONALITY")
    print("=" * 60)

    # Metrics
    print("\n1. Performance Metrics:")
    evaluator = Evaluator()
    metrics = evaluator.compute_metrics(y_test.to_numpy(), y_pred, y_prob)
    print(f"   ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"   PR AUC: {metrics['pr_auc']:.4f}")
    print(f"   F1 Score: {metrics['f1_score']:.4f}")

    # Get precision and recall from classification report
    class_report = metrics.get('classification_report', {})
    if isinstance(class_report, dict) and '1' in class_report:  # fraud class
        fraud_metrics = class_report['1']
        print(f"   Precision (Fraud): {fraud_metrics.get('precision', 0):.4f}")
        print(f"   Recall (Fraud): {fraud_metrics.get('recall', 0):.4f}")

    # Business Cost Optimization
    print("\n2. Business Cost Optimization:")
    config = ConfigParser(str(PROJECT_ROOT / "config/settings.yaml"))
    optimizer = BusinessCostOptimizer(
        false_positive_cost=float(config.get("false_positive_cost", 1.0)),
        false_negative_cost=float(config.get("false_negative_cost", 10.0)),
    )
    threshold_details = optimizer.compute_threshold(y_test.to_numpy(), y_prob)
    print(f"   Optimal threshold: {threshold_details['best_threshold']:.3f}")
    print(f"   Minimum cost: {threshold_details['lowest_cost']:.2f}")

    # Explainability
    print("\n3. Model Explainability (SHAP):")
    explainer = XAIExplainer(ensemble.model, feature_names=X_train_scaled.columns.tolist())
    print("   SHAP explainer initialized")
    print("   Note: Full SHAP analysis would generate plots (demonstrated in pipeline)")

    return metrics, threshold_details


def demonstrate_deployment_functionality(ensemble, preprocessor):
    """Demonstrate deployment capabilities."""
    print("\n" + "=" * 60)
    print("DEMONSTRATING DEPLOYMENT FUNCTIONALITY")
    print("=" * 60)

    # Model Registry
    print("\n1. Model Serialization:")
    registry = ModelRegistry(str(PROJECT_ROOT / "models"))
    model_path = registry.save_artifact(ensemble.model, "demo_ensemble")
    scaler_path = registry.save_artifact(preprocessor.scaler, "demo_scaler")
    print(f"   Model saved to: {model_path}")
    print(f"   Scaler saved to: {scaler_path}")

    # API Demonstration
    print("\n2. API Prediction:")
    api = FraudDetectionAPI(model_path, scaler_path, threshold=0.5)

    # Create a sample transaction (using first row from test data)
    sample_transaction = {
        "Time": 406.0,
        "Amount": 0.0,
        "V1": -2.312226542,
        "V2": 1.951992011,
        "V3": -1.609850732,
        "V4": 3.997905588,
        "V5": -0.522187865,
        "V6": -1.426545319,
        "V7": -2.537387306,
        "V8": 1.391657248,
        "V9": -2.770089277,
        "V10": -2.772272145,
        "V11": 3.202033207,
        "V12": -2.899907388,
        "V13": -0.595221881,
        "V14": -4.289253782,
        "V15": 0.38972412,
        "V16": -1.14074718,
        "V17": -2.830055675,
        "V18": -0.016822468,
        "V19": 0.416955705,
        "V20": 0.126910559,
        "V21": 0.517232371,
        "V22": -0.035049369,
        "V23": -0.465211076,
        "V24": 0.320198199,
        "V25": 0.044519167,
        "V26": 0.177839798,
        "V27": 0.261145003,
        "V28": -0.143275875
    }

    result = api.predict(sample_transaction)
    print(f"   Sample prediction: {result}")

    return model_path, scaler_path


def demonstrate_monitoring_functionality(X_train_scaled, X_test_scaled):
    """Demonstrate monitoring capabilities."""
    print("\n" + "=" * 60)
    print("DEMONSTRATING MONITORING FUNCTIONALITY")
    print("=" * 60)

    # Data Drift Detection
    print("\n1. Data Drift Detection:")
    drift_detector = DataDriftDetector(X_train_scaled)
    drift_report = drift_detector.detect_drift(X_test_scaled, significance_level=0.05)

    drifted_features = [k for k, v in drift_report.items() if v]
    print(f"   Drift analysis completed")
    print(f"   Features with detected drift: {drifted_features}")

    return drift_report


def demonstrate_visualization_functionality(df, y_test, y_pred, y_prob, ensemble, X_train_scaled):
    """Demonstrate visualization capabilities."""
    print("\n" + "=" * 60)
    print("DEMONSTRATING VISUALIZATION FUNCTIONALITY")
    print("=" * 60)

    output_dir = PROJECT_ROOT / "outputs/demo_output"
    output_dir.mkdir(exist_ok=True)

    visualizer = Visualizer(str(output_dir))

    print("\n1. Data Visualizations:")
    visualizer.plot_class_distribution(df, target_column="Class")
    visualizer.plot_amount_distribution(df)
    visualizer.plot_correlation_matrix(df.select_dtypes(include=["number"]))
    visualizer.plot_missing_values(df)
    print("   Data visualization plots saved")

    print("\n2. Model Evaluation Visualizations:")
    visualizer.plot_confusion_matrix(y_test.to_numpy(), y_pred)
    visualizer.plot_roc_curve(y_test.to_numpy(), y_prob)
    visualizer.plot_precision_recall_curve(y_test.to_numpy(), y_prob)
    visualizer.plot_feature_importances(ensemble.model, X_train_scaled.columns.tolist())
    print("   Model evaluation plots saved")

    print(f"\n   All visualizations saved to: {output_dir}")


def main():
    """Main demonstration function."""
    print("FRAUD DETECTION LIBRARY - COMPREHENSIVE FUNCTIONALITY DEMONSTRATION")
    print("=" * 80)
    print(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        # Core functionality
        demonstrate_core_functionality()

        # Data functionality
        df, engineered_df, split_result, X_train_scaled, X_test_scaled, preprocessor = demonstrate_data_functionality()

        # Modeling functionality
        ensemble, y_pred, y_prob = demonstrate_modeling_functionality(
            X_train_scaled, split_result.y_train, X_test_scaled
        )

        # Evaluation functionality
        metrics, threshold_details = demonstrate_evaluation_functionality(
            split_result.y_test, y_pred, y_prob, ensemble, X_train_scaled
        )

        # Deployment functionality
        model_path, scaler_path = demonstrate_deployment_functionality(ensemble, preprocessor)

        # Monitoring functionality
        drift_report = demonstrate_monitoring_functionality(X_train_scaled, X_test_scaled)

        # Visualization functionality
        demonstrate_visualization_functionality(df, split_result.y_test, y_pred, y_prob, ensemble, X_train_scaled)

        # Summary
        print("\n" + "=" * 80)
        print("DEMONSTRATION SUMMARY")
        print("=" * 80)
        print("[OK] Core: Configuration and logging working")
        print("[OK] Data: Ingestion, EDA, feature engineering, preprocessing working")
        print("[OK] Modeling: Ensemble training, imbalance handling working")
        print("[OK] Evaluation: Metrics, cost optimization, explainability working")
        print("[OK] Deployment: Model serialization, API prediction working")
        print("[OK] Monitoring: Data drift detection working")
        print("[OK] Visualization: All plots generated successfully")
        print("\nALL LIBRARY FUNCTIONALITIES DEMONSTRATED SUCCESSFULLY!")
        print(f"   Model artifacts saved to: {Path(model_path).parent}")
        print(f"   Visualizations saved to: {PROJECT_ROOT / 'outputs/demo_output'}")

    except Exception as e:
        print(f"\n[ERROR] Error during demonstration: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print(f"\nCompleted at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())