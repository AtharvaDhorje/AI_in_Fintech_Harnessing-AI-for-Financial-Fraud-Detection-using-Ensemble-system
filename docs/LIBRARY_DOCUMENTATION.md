# Fraud Detection Pipeline - Comprehensive Library Reference

## Overview

The fraud detection framework is a modular, end-to-end machine learning pipeline for credit card fraud detection. It orchestrates data ingestion, exploratory analysis, preprocessing, model training, evaluation, and deployment through a sophisticated ensemble approach with business-aware optimization.

**Architecture Quick Reference:**
- **Core**: Configuration management and logging
- **Data**: Ingestion, analysis, preprocessing, and feature engineering
- **Modeling**: Base models, ensemble classification, imbalance handling, hyperparameter tuning, and anomaly detection
- **Evaluation**: Metrics computation, model explainability, and business cost optimization
- **Deployment**: Model serialization, REST API serving, and transaction simulation
- **Monitoring**: Data drift detection
- **Visualization**: Comprehensive plotting utilities

---

## Module Breakdown

### 1. **Core Module** (`src/fraud_detection/core/`)

#### 1.1 `ConfigParser` ([config_parser.py](src/fraud_detection/core/config_parser.py))

**Purpose**: Load and manage configuration settings from YAML files.

**Main Methods**:
- `__init__(config_path: str = "settings.yaml")` — Initialize the parser with a YAML configuration file
- `get(key: str, default: Any = None)` → `Any` — Retrieve a configuration value with optional default
- `get_model_params()` → `dict` — Get hyperparameter dictionary for model training
- `get_data_path()` → `str` — Get the dataset path
- `get_random_state()` → `int` — Get the random state for reproducibility

**Key Features**:
- Validates configuration file existence
- Validates configuration format (must be a mapping)
- Provides safe getter methods with defaults

---

#### 1.2 `LoggerManager` ([logger.py](src/fraud_detection/core/logger.py))

**Purpose**: Manage application logging with console and rotating file handlers.

**Main Methods**:
- `__init__(log_dir: str = "logs", log_file: str = "fraud_detection.log", level: int = logging.INFO)` — Initialize logger with directory, filename, and logging level
- `get_logger()` → `logging.Logger` — Return the configured logger instance

**Key Features**:
- Dual-handler setup: Console output and rotating file handler (max 10MB per file, 5 backups)
- UTF-8 encoding
- Prevents duplicate handlers
- Formatted timestamps with log levels

---

### 2. **Data Module** (`src/fraud_detection/data/`)

#### 2.1 `DataIngestor` ([ingestion.py](src/fraud_detection/data/ingestion.py))

**Purpose**: Load and validate CSV fraud detection datasets.

**Main Methods**:
- `__init__(source_path: str)` — Initialize with path to CSV file and validate
- `get_data()` → `pd.DataFrame` — Return a copy of the ingested and validated dataset

**Required Columns**: `Time`, `Amount`, `Class`

**Key Features**:
- Validates file existence
- Ensures dataset is not empty
- Checks for required columns (fraud labels, time, amount)
- Raises `DataValidationError` on validation failures

---

#### 2.2 `EDAAnalyzer` ([eda.py](src/fraud_detection/data/eda.py))

**Purpose**: Perform exploratory data analysis on fraud detection data.

**Main Methods**:
- `__init__(data_frame: pd.DataFrame)` — Initialize with input DataFrame
- `summary_statistics()` → `pd.DataFrame` — Return descriptive statistics for numeric features
- `class_distribution()` → `pd.DataFrame` — Return the distribution of target class labels (normalized proportions)
- `missing_value_report()` → `pd.DataFrame` — Return missing value counts and percentages for each column

**Key Features**:
- Provides quick statistical overview
- Identifies class imbalance patterns
- Reports data quality issues

---

#### 2.3 `FeatureEngineer` ([feature_engineering.py](src/fraud_detection/data/feature_engineering.py))

**Purpose**: Generate derived features for credit card fraud detection.

**Main Methods**:
- `__init__(data_frame: pd.DataFrame)` — Initialize with input DataFrame
- `bin_amount(bins: list[float] | None = None)` → `pd.DataFrame` — Create a binned amount feature (default bins: 0, 50, 100, 500, 1000, 5000, max); returns modified DataFrame with `AmountBin` column
- `add_cyclic_time_features()` → `pd.DataFrame` — Extract cyclic time-of-day features from the `Time` column; creates `TimeSin` and `TimeCos` columns using 24-hour sinusoidal encoding

**Key Features**:
- Captures transaction magnitude through binning
- Encodes cyclical time patterns (fraud patterns vary by time of day)
- Prevents temporal boundaries (midnight wrap-around) with sine/cosine encoding

---

#### 2.4 `DataPreprocessor` ([preprocessing.py](src/fraud_detection/data/preprocessing.py))

**Purpose**: Preprocess fraud detection data with splitting and scaling.

**Main Classes**:
- `SplitResult` — Dataclass holding train/test splits:
  - `X_train: pd.DataFrame`
  - `X_test: pd.DataFrame`
  - `y_train: pd.Series`
  - `y_test: pd.Series`

**Main Methods** (`DataPreprocessor`):
- `__init__(test_size: float = 0.2, random_state: int = 42)` — Initialize with test/train ratio and random state
- `split(data_frame: pd.DataFrame, target_column: str = "Class")` → `SplitResult` — Split dataset with stratification to preserve class distribution
- `scale(X_train: pd.DataFrame, X_test: pd.DataFrame)` → `Tuple[pd.DataFrame, pd.DataFrame]` — Scale numeric columns using `RobustScaler` (fits on training data only to prevent leakage)

**Numeric Columns**: `Time`, `Amount`

**Key Features**:
- Stratified splitting maintains class proportions
- RobustScaler reduces outlier influence (better than StandardScaler for fraud data)
- Prevents train/test leakage through fit-transform pattern

---

### 3. **Modeling Module** (`src/fraud_detection/modeling/`)

#### 3.1 `BaseFraudModel` ([base_model.py](src/fraud_detection/modeling/base_model.py))

**Purpose**: Abstract base class defining the interface for fraud detection models.

**Abstract Methods**:
- `train(X_train: Any, y_train: Any)` → `None` — Train the model
- `predict(X: Any)` → `Any` — Predict class labels
- `predict_proba(X: Any)` → `Any` — Predict class probabilities
- `save(destination: str)` → `None` — Serialize model to disk

---

#### 3.2 `EnsembleClassifier` ([ensemble.py](src/fraud_detection/modeling/ensemble.py))

**Purpose**: A soft-voting ensemble combining tree-based supervised models (Random Forest + XGBoost).

**Main Methods**:
- `__init__(random_state: int = 42, rf_params: dict | None = None, xgb_params: dict | None = None)` — Initialize with optional hyperparameters
  - Default RF params: 100 estimators, max_depth=10, parallel jobs
  - Default XGBoost params: 100 estimators, max_depth=6, logloss metric
- `train(X_train: object, y_train: object)` → `None` — Train the ensemble
- `predict(X: object)` → `np.ndarray` — Return class labels
- `predict_proba(X: object)` → `np.ndarray` — Return class probabilities (shape: n_samples × 2)
- `save(destination: str)` → `None` — Serialize using joblib

**Key Features**:
- Soft voting averages probability predictions (more stable than hard voting)
- Parallel execution via `n_jobs=-1`
- Combines Random Forest's robustness with XGBoost's gradient boosting

---

#### 3.3 `ImbalanceHandler` ([imbalance.py](src/fraud_detection/modeling/imbalance.py))

**Purpose**: Handle training data imbalance using SMOTE (Synthetic Minority Over-sampling Technique).

**Main Methods**:
- `__init__(random_state: int = 42, k_neighbors: int = 5)` — Initialize SMOTE with reproducibility and matching neighbors
- `fit_resample(X_train: pd.DataFrame, y_train: pd.Series)` → `Tuple[pd.DataFrame, pd.Series]` — Apply SMOTE to training data; returns resampled features and labels

**Key Features**:
- Prevents data leakage by applying only to training data
- Preserves column structure and names
- Default k_neighbors=5 creates synthetic minority samples

---

#### 3.4 `HyperparameterTuner` ([tuning.py](src/fraud_detection/modeling/tuning.py))

**Purpose**: Optimize ensemble hyperparameters using randomized search with cross-validation.

**Main Methods**:
- `__init__(model: EnsembleClassifier, n_iter: int = 20, cv: int = 3, random_state: int = 42)` — Initialize tuner with model and search parameters
- `tune(X_train: Any, y_train: Any, param_distributions: dict[str, list[Any]])` → `dict[str, Any]` — Perform randomized search; returns best parameters and updates model in-place

**Key Features**:
- Uses `RandomizedSearchCV` for efficiency (samples n_iter combinations)
- Scores by ROC-AUC (appropriate for imbalanced fraud data)
- Parallel execution via `n_jobs=-1`
- Raises error if model is already trained

---

#### 3.5 `AnomalyDetector` ([anomaly.py](src/fraud_detection/modeling/anomaly.py))

**Purpose**: Detect anomalous transactions using unsupervised methods (Isolation Forest).

**Main Methods**:
- `__init__(contamination: float = 0.001, random_state: int = 42)` — Initialize with expected anomaly proportion and random state
- `fit(X_train: pd.DataFrame)` → `None` — Train the anomaly detector
- `predict(X: pd.DataFrame)` → `np.ndarray` — Return anomaly scores (-1 for anomalies, 1 for normal)
- `predict_proba(X: pd.DataFrame)` → `np.ndarray` — Return anomaly probabilities (higher values indicate anomalies)

**Key Features**:
- Unsupervised approach doesn't require labeled data
- Contamination parameter controls sensitivity
- Suitable for novelty detection in production

---

### 4. **Evaluation Module** (`src/fraud_detection/evaluation/`)

#### 4.1 `Evaluator` ([metrics.py](src/fraud_detection/evaluation/metrics.py))

**Purpose**: Compute comprehensive fraud detection performance metrics.

**Main Methods**:
- `__init__()` — No parameters required
- `compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray)` → `dict[str, float]` — Calculate classification metrics; returns dictionary with:
  - `accuracy`, `precision`, `recall`, `f1_score`
  - `roc_auc`, `pr_auc` (area under curves)
  - `confusion_matrix` (as nested list)

**Key Features**:
- Handles binary classification metrics
- Includes both threshold-dependent and independent metrics
- Suitable for imbalanced datasets (PR-AUC preferred over ROC-AUC)

---

#### 4.2 `XAIExplainer` ([explainability.py](src/fraud_detection/evaluation/explainability.py))

**Purpose**: Generate model explanations using SHAP (SHapley Additive exPlanations).

**Main Methods**:
- `__init__(model: Any, feature_names: list[str])` — Initialize with trained model and feature names
- `summary_plot(X: pd.DataFrame, save_path: str | None = None, sample_size: int = 1000)` → `None` — Create SHAP summary plot showing feature importance and impact
- `waterfall_plot(instance: pd.Series, save_path: str | None = None)` → `None` — Explain individual prediction with waterfall plot
- `force_plot(instance: pd.Series, save_path: str | None = None)` → `None` — Visualize single prediction explanation

**Key Features**:
- Uses TreeExplainer for tree-based models (fast and accurate)
- Supports sampling for large datasets
- Saves plots to disk for reporting

---

#### 4.3 `BusinessCostOptimizer` ([cost_optimization.py](src/fraud_detection/evaluation/cost_optimization.py))

**Purpose**: Optimize classification threshold based on business costs of false positives/negatives.

**Main Methods**:
- `__init__(false_positive_cost: float = 1.0, false_negative_cost: float = 10.0)` — Initialize with relative costs (FN typically more expensive)
- `compute_threshold(y_true: np.ndarray, y_prob: np.ndarray)` → `dict[str, Any]` — Find optimal threshold; returns:
  - `best_threshold`: Optimal probability cutoff
  - `lowest_cost`: Minimum expected cost
  - `cost_curve`: DataFrame with threshold vs cost analysis

**Key Features**:
- Minimizes total business cost rather than classification error
- Returns detailed cost analysis for different thresholds
- Configurable cost ratios for different business contexts

---

### 5. **Deployment Module** (`src/fraud_detection/deployment/`)

#### 5.1 `ModelRegistry` ([serialization.py](src/fraud_detection/deployment/serialization.py))

**Purpose**: Serialize and version models, scalers, and explainers with timestamping.

**Main Methods**:
- `__init__(registry_dir: str = "model_registry")` — Initialize with registry directory (creates if needed)
- `save_artifact(artifact: Any, name: str)` → `str` — Serialize artifact with timestamp; returns full path
- `load_artifact(artifact_path: str)` → `Any` — Deserialize artifact from path

**Key Features**:
- Automatic timestamp versioning (YYYYMMDD_HHMMSS format)
- Joblib serialization (supports sklearn models)
- Path validation and error handling

---

#### 5.2 `FraudDetectionAPI` ([api.py](src/fraud_detection/deployment/api.py))

**Purpose**: Serve fraud detection predictions via REST API using FastAPI.

**Main Methods**:
- `__init__(model_path: str, scaler_path: str, threshold: float = 0.5)` — Initialize with serialized model/scaler paths and decision threshold
- `predict(transaction: dict[str, float])` → `dict[str, Any]` — Predict single transaction; returns prediction result with:
  - `fraud_probability`
  - `is_fraud` (boolean based on threshold)
  - `prediction_timestamp`

**Key Features**:
- Asynchronous prediction endpoint
- Input validation using Pydantic
- JSON response format
- Error handling for invalid inputs

---

#### 5.3 `TransactionSimulator` ([simulator.py](src/fraud_detection/deployment/simulator.py))

**Purpose**: Simulate real-time transaction streams for testing and demonstration.

**Main Methods**:
- `__init__(data_path: str, api_url: str = "http://localhost:8000", batch_size: int = 10)` — Initialize with dataset and API endpoint
- `simulate_stream(delay: float = 1.0)` → `None` — Stream transactions to API with configurable delay
- `get_simulation_stats()` → `dict[str, Any]` — Return statistics on simulated transactions

**Key Features**:
- Batched API requests for efficiency
- Configurable streaming rate
- Tracks response times and success rates
- Suitable for load testing and demonstration

---

#### 5.4 `StreamingAgent` ([streaming_agent.py](src/fraud_detection/deployment/streaming_agent.py))

**Purpose**: Advanced streaming agent for real-time fraud detection with drift monitoring.

**Main Methods**:
- `__init__(model_path: str, scaler_path: str, drift_detector_path: str, threshold: float = 0.5)` — Initialize with all required artifacts
- `process_transaction(transaction: dict[str, float])` → `dict[str, Any]` — Process single transaction with drift checking
- `update_model_if_needed()` → `None` — Trigger model retraining if drift detected

**Key Features**:
- Integrates prediction, scaling, and drift detection
- Maintains prediction history for drift analysis
- Supports model updates based on drift thresholds
- Production-ready with comprehensive error handling

---

### 6. **Monitoring Module** (`src/fraud_detection/monitoring/`)

#### 6.1 `DataDriftDetector` ([drift_detection.py](src/fraud_detection/monitoring/drift_detection.py))

**Purpose**: Monitor data distribution changes using statistical tests.

**Main Methods**:
- `__init__(reference_data: pd.DataFrame, significance_level: float = 0.05)` — Initialize with baseline data distribution
- `detect_drift(current_data: pd.DataFrame, test: str = "ks")` → `dict[str, Any]` — Test for drift; returns drift report with:
  - Feature-wise p-values
  - Drift flags (True if p-value < significance_level)
  - Test statistics

**Supported Tests**:
- `ks`: Kolmogorov-Smirnov test (distribution comparison)
- `chi2`: Chi-squared test (categorical features)

**Key Features**:
- Feature-level drift detection
- Configurable significance thresholds
- Supports both numerical and categorical features

---

### 7. **Visualization Module** (`src/fraud_detection/visualization.py`)

**Purpose**: Generate comprehensive plots for fraud detection analysis and reporting.

**Main Methods** (`Visualizer`):
- `__init__(output_dir: str)` — Initialize with output directory for saving plots
- `plot_class_distribution(data: pd.DataFrame, target_column: str = "Class")` → `None` — Bar plot of class proportions
- `plot_amount_distribution(data: pd.DataFrame)` → `None` — Histogram of transaction amounts
- `plot_correlation_matrix(data: pd.DataFrame)` → `None` — Heatmap of feature correlations
- `plot_missing_values(data: pd.DataFrame)` → `None` — Bar plot of missing value percentages
- `plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray)` → `None` — Confusion matrix heatmap
- `plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray)` → `None` — ROC curve with AUC
- `plot_precision_recall_curve(y_true: np.ndarray, y_prob: np.ndarray)` → `None` — Precision-recall curve with AUC
- `plot_feature_importances(model: Any, feature_names: list[str])` → `None` — Feature importance bar plot

**Key Features**:
- Automatic plot saving to PNG files
- Consistent styling and formatting
- Handles both pandas DataFrames and numpy arrays
- Suitable for EDA and model evaluation reporting

---

## Usage Examples

### Basic Pipeline Execution

```python
from fraud_detection.core.config_parser import ConfigParser
from fraud_detection.data.ingestion import DataIngestor
from fraud_detection.data.preprocessing import DataPreprocessor
from fraud_detection.modeling.ensemble import EnsembleClassifier
from fraud_detection.evaluation.metrics import Evaluator

# Load configuration
config = ConfigParser("settings.yaml")

# Ingest data
ingestor = DataIngestor(config.get_data_path())
df = ingestor.get_data()

# Preprocess
preprocessor = DataPreprocessor(test_size=0.2, random_state=config.get_random_state())
split = preprocessor.split(df)
X_train_scaled, X_test_scaled = preprocessor.scale(split.X_train, split.X_test)

# Train model
model = EnsembleClassifier(random_state=config.get_random_state())
model.train(X_train_scaled, split.y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]
evaluator = Evaluator()
metrics = evaluator.compute_metrics(split.y_test.to_numpy(), y_pred, y_prob)
print(f"ROC AUC: {metrics['roc_auc']:.3f}")
```

### API Deployment

```python
from fraud_detection.deployment.api import FraudDetectionAPI

# Initialize API
api = FraudDetectionAPI(
    model_path="model_registry/fraud_ensemble_20240101_120000.joblib",
    scaler_path="model_registry/fraud_scaler_20240101_120000.joblib",
    threshold=0.5
)

# Make prediction
transaction = {"Time": 123456, "Amount": 150.0, "V1": -1.2, ...}
result = api.predict(transaction)
print(f"Fraud probability: {result['fraud_probability']:.3f}")
```

---

## Configuration Reference

The pipeline uses a YAML configuration file (`settings.yaml`) with the following structure:

```yaml
# Data settings
data_path: "creditcard.csv"
test_size: 0.2

# Model settings
random_state: 42
model_params:
  rf_n_estimators: 100
  xgb_max_depth: 6

# Business costs
false_positive_cost: 1.0
false_negative_cost: 10.0

# Output directories
visualization_dir: "image_output_results"
model_registry_dir: "model_registry"
shap_summary_path: "shap_summary.png"

# Monitoring
drift_significance: 0.05
```

---

## Dependencies

**Core Dependencies**:
- `numpy`, `pandas`, `scikit-learn`
- `imbalanced-learn` (for SMOTE)
- `xgboost` (ensemble component)
- `shap` (explainability)
- `matplotlib` (visualization)
- `scipy` (statistical tests)
- `pyyaml` (configuration)
- `joblib` (serialization)

**Optional (API)**:
- `fastapi`, `uvicorn` (web serving)

---

## Best Practices

1. **Data Handling**: Always use stratified splitting for imbalanced datasets
2. **Model Training**: Apply SMOTE only to training data to prevent leakage
3. **Evaluation**: Use PR-AUC instead of ROC-AUC for imbalanced classification
4. **Threshold Optimization**: Consider business costs when setting prediction thresholds
5. **Monitoring**: Regularly check for data drift in production
6. **Explainability**: Use SHAP for model interpretability and regulatory compliance
7. **Versioning**: Use ModelRegistry for reproducible model deployment

---

This documentation provides a complete reference for the fraud detection library. Each component is designed to be modular and composable, allowing for flexible pipeline construction based on specific use cases and requirements.