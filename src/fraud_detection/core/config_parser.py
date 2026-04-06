import yaml
from pathlib import Path
from typing import Any


class ConfigParser:
    """Load configuration settings from a YAML file."""

    def __init__(self, config_path: str = "settings.yaml") -> None:
        self.config_path = Path(config_path)
        self.config = self._load_config()

    def _load_config(self) -> dict:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Configuration file must define a mapping of settings.")

        return config

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a configuration value with an optional default."""
        return self.config.get(key, default)

    def get_model_params(self) -> dict:
        """Get the hyperparameter dictionary for model training."""
        return self.config.get("model_params", {})

    def get_data_path(self) -> str:
        """Get the dataset path from configuration."""
        return self.config.get("data_path", "creditcard.csv")

    def get_random_state(self) -> int:
        """Get the random state for reproducibility."""
        return int(self.config.get("random_state", 42))
