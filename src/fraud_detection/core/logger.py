import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


class LoggerManager:
    """Manage application logging with console and rotating file handlers."""

    def __init__(self, log_dir: str = "logs", log_file: str = "fraud_detection.log", level: int = logging.INFO) -> None:
        self.log_dir = Path(log_dir)
        self.log_file = log_file
        self.level = level
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.logger = self._configure_logger()

    def _configure_logger(self) -> logging.Logger:
        logger = logging.getLogger("fraud_detection")
        logger.setLevel(self.level)
        logger.propagate = False

        if not logger.handlers:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(self.level)
            console_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            console_handler.setFormatter(console_formatter)

            file_handler = RotatingFileHandler(
                self.log_dir / self.log_file,
                maxBytes=10_000_000,
                backupCount=5,
                encoding="utf-8",
            )
            file_handler.setLevel(self.level)
            file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            file_handler.setFormatter(file_formatter)

            logger.addHandler(console_handler)
            logger.addHandler(file_handler)

        return logger

    def get_logger(self) -> logging.Logger:
        """Return the configured logger."""
        return self.logger
