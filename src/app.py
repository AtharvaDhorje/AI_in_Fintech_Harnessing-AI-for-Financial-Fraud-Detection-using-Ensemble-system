from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fraud_detection.deployment.api import FraudDetectionAPI, TransactionPayload


def _latest_artifact(models_dir: Path, keyword: str) -> Path:
    matches = sorted(path for path in models_dir.glob("*.joblib") if keyword in path.name)
    if not matches:
        raise FileNotFoundError(f"No '{keyword}' artifact found in {models_dir}")
    return matches[-1]


def run_cli(input_csv: Path, output_csv: Path) -> None:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    models_dir = Path("models")
    latest_model = _latest_artifact(models_dir, "ensemble")
    latest_scaler = _latest_artifact(models_dir, "scaler")

    api = FraudDetectionAPI(str(latest_model), str(latest_scaler))
    source_df = pd.read_csv(input_csv)

    field_map = getattr(TransactionPayload, "model_fields", None)
    if field_map is None:
        field_map = getattr(TransactionPayload, "__fields__", {})
    required_columns = list(field_map.keys())
    missing_columns = [column for column in required_columns if column not in source_df.columns]
    if missing_columns:
        raise ValueError(f"Input CSV is missing required columns: {missing_columns}")

    prediction_rows: list[dict[str, object]] = []
    for _, row in source_df.iterrows():
        payload = {column: float(row[column]) for column in required_columns}
        prediction_rows.append(api.predict(payload))

    result_df = source_df.copy()
    result_df["Prediction"] = [item["prediction"] for item in prediction_rows]
    result_df["FraudProbability"] = [item["fraud_probability"] for item in prediction_rows]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)

    print(f"Model: {latest_model.name}")
    print(f"Scaler: {latest_scaler.name}")
    print(f"Rows scored: {len(result_df)}")
    print(f"Saved predictions to: {output_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fraud predictions from CSV using latest saved model artifacts.")
    parser.add_argument("--input", required=True, type=Path, help="Path to input CSV file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/predictions/predictions.csv"),
        help="Path to output predictions CSV",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cli(args.input, args.output)
