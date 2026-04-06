from __future__ import annotations

import joblib
from datetime import datetime
from pathlib import Path
from typing import Any


class ModelRegistry:
    """Serialize and version models, scalers, and explainers."""

    def __init__(self, registry_dir: str = "model_registry") -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)

    def save_artifact(self, artifact: Any, name: str) -> str:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"{name}_{timestamp}.joblib"
        destination = self.registry_dir / filename
        joblib.dump(artifact, destination)
        return str(destination)

    def load_artifact(self, artifact_path: str) -> Any:
        path = Path(artifact_path)
        if not path.exists():
            raise FileNotFoundError(f"Serialized artifact not found: {path}")
        return joblib.load(path)
