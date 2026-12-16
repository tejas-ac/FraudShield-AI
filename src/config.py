"""Application configuration and structured secret-safe logging for FraudShield AI."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DatasetName = Literal["sparkov", "paysim", "ulb"]

_DEFAULT_BASE_DIR: Path = Path(__file__).resolve().parent.parent
_SECRET_ENV_PATTERN: re.Pattern[str] = re.compile(
    r"(GEMINI_API_KEY\s*[=:]\s*)([^\s\"',;]+)", re.IGNORECASE
)

_STANDARD_LOG_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class Settings(BaseSettings):
    """Typed environment configuration for FraudShield AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=False,
    )

    PRIMARY_DATASET: DatasetName = "sparkov"
    DATABASE_URL: str = "sqlite:///data/fraudshield.db"
    ALLOWED_ORIGINS: str = "http://localhost:8501,http://127.0.0.1:8501"
    GEMINI_API_KEY: SecretStr | None = Field(default=None, repr=False)

    BASE_DIR: Path = Field(default_factory=lambda: _DEFAULT_BASE_DIR)
    DATA_DIR: Path = Field(default_factory=lambda: _DEFAULT_BASE_DIR / "data")
    RAW_DATA_DIR: Path = Field(default_factory=lambda: _DEFAULT_BASE_DIR / "data" / "raw")
    PROCESSED_DATA_DIR: Path = Field(
        default_factory=lambda: _DEFAULT_BASE_DIR / "data" / "processed"
    )
    FEATURES_DATA_DIR: Path = Field(
        default_factory=lambda: _DEFAULT_BASE_DIR / "data" / "features"
    )
    ARTIFACTS_DIR: Path = Field(default_factory=lambda: _DEFAULT_BASE_DIR / "artifacts")
    FEATURE_ARTIFACTS_DIR: Path = Field(
        default_factory=lambda: _DEFAULT_BASE_DIR / "artifacts" / "features"
    )
    MODEL_ARTIFACTS_DIR: Path = Field(
        default_factory=lambda: _DEFAULT_BASE_DIR / "artifacts" / "models"
    )
    REPORTS_DIR: Path = Field(default_factory=lambda: _DEFAULT_BASE_DIR / "reports")

    DUCKDB_MEMORY_LIMIT: str = "4GB"
    DUCKDB_THREADS: int = 4

    @model_validator(mode="after")
    def _resolve_directories(self) -> Settings:
        """Derive child directories from BASE_DIR/DATA_DIR when not explicitly overridden."""
        fields_set = self.model_fields_set
        if "BASE_DIR" in fields_set and "DATA_DIR" not in fields_set:
            self.DATA_DIR = self.BASE_DIR / "data"
        if ("BASE_DIR" in fields_set or "DATA_DIR" in fields_set) and (
            "RAW_DATA_DIR" not in fields_set
        ):
            self.RAW_DATA_DIR = self.DATA_DIR / "raw"
        if ("BASE_DIR" in fields_set or "DATA_DIR" in fields_set) and (
            "PROCESSED_DATA_DIR" not in fields_set
        ):
            self.PROCESSED_DATA_DIR = self.DATA_DIR / "processed"
        if ("BASE_DIR" in fields_set or "DATA_DIR" in fields_set) and (
            "FEATURES_DATA_DIR" not in fields_set
        ):
            self.FEATURES_DATA_DIR = self.DATA_DIR / "features"
        if "BASE_DIR" in fields_set and "ARTIFACTS_DIR" not in fields_set:
            self.ARTIFACTS_DIR = self.BASE_DIR / "artifacts"
        if ("BASE_DIR" in fields_set or "ARTIFACTS_DIR" in fields_set) and (
            "FEATURE_ARTIFACTS_DIR" not in fields_set
        ):
            self.FEATURE_ARTIFACTS_DIR = self.ARTIFACTS_DIR / "features"
        if ("BASE_DIR" in fields_set or "ARTIFACTS_DIR" in fields_set) and (
            "MODEL_ARTIFACTS_DIR" not in fields_set
        ):
            self.MODEL_ARTIFACTS_DIR = self.ARTIFACTS_DIR / "models"
        if "BASE_DIR" in fields_set and "REPORTS_DIR" not in fields_set:
            self.REPORTS_DIR = self.BASE_DIR / "reports"
        return self

    def raw_dataset_dir(self, dataset: DatasetName | None = None) -> Path:
        """Return the raw data directory for a specific dataset."""
        ds = dataset or self.PRIMARY_DATASET
        return self.RAW_DATA_DIR / ds

    def processed_dataset_dir(self, dataset: DatasetName | None = None) -> Path:
        """Return the processed Parquet output directory for a specific dataset."""
        ds = dataset or self.PRIMARY_DATASET
        return self.PROCESSED_DATA_DIR / ds

    def features_dataset_dir(self, dataset: DatasetName | None = None) -> Path:
        """Return the offline engineered features Parquet directory for a dataset."""
        ds = dataset or self.PRIMARY_DATASET
        return self.FEATURES_DATA_DIR / ds

    def model_dataset_dir(self, dataset: DatasetName | None = None) -> Path:
        """Return the trained model artifacts directory for a dataset."""
        ds = dataset or self.PRIMARY_DATASET
        return self.MODEL_ARTIFACTS_DIR / ds

    def ensure_directories(self, dataset: DatasetName | None = None) -> None:
        """Create required data and report directories if they do not exist."""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.FEATURES_DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        self.FEATURE_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        self.MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        self.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        self.raw_dataset_dir(dataset).mkdir(parents=True, exist_ok=True)
        self.processed_dataset_dir(dataset).mkdir(parents=True, exist_ok=True)
        self.features_dataset_dir(dataset).mkdir(parents=True, exist_ok=True)
        self.model_dataset_dir(dataset).mkdir(parents=True, exist_ok=True)

    def allowed_origins_list(self) -> list[str]:
        """Parse comma-separated `ALLOWED_ORIGINS` into a clean list of origin URLs."""
        origins = [item.strip() for item in self.ALLOWED_ORIGINS.split(",") if item.strip()]
        return origins or ["http://localhost:8501", "http://127.0.0.1:8501"]

    def safe_dict(self) -> dict[str, Any]:
        """Return a dictionary safe for structured logging with secrets stripped."""
        return {
            "PRIMARY_DATASET": self.PRIMARY_DATASET,
            "DATABASE_URL": self.DATABASE_URL,
            "ALLOWED_ORIGINS": self.allowed_origins_list(),
            "BASE_DIR": str(self.BASE_DIR),
            "DATA_DIR": str(self.DATA_DIR),
            "RAW_DATA_DIR": str(self.RAW_DATA_DIR),
            "PROCESSED_DATA_DIR": str(self.PROCESSED_DATA_DIR),
            "FEATURES_DATA_DIR": str(self.FEATURES_DATA_DIR),
            "ARTIFACTS_DIR": str(self.ARTIFACTS_DIR),
            "FEATURE_ARTIFACTS_DIR": str(self.FEATURE_ARTIFACTS_DIR),
            "MODEL_ARTIFACTS_DIR": str(self.MODEL_ARTIFACTS_DIR),
            "REPORTS_DIR": str(self.REPORTS_DIR),
            "DUCKDB_MEMORY_LIMIT": self.DUCKDB_MEMORY_LIMIT,
            "DUCKDB_THREADS": self.DUCKDB_THREADS,
            "HAS_GEMINI_API_KEY": self.GEMINI_API_KEY is not None,
        }


def _redact_text(text: str, secrets: tuple[str, ...]) -> str:
    """Scrub known secret values and GEMINI_API_KEY=... patterns from text."""
    redacted = _SECRET_ENV_PATTERN.sub(r"\1[REDACTED]", text)
    for secret in secrets:
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _sanitize_value(value: Any, secrets: tuple[str, ...]) -> Any:
    """Recursively sanitize values before serializing into structured logs."""
    if isinstance(value, SecretStr):
        return "[REDACTED]"
    if isinstance(value, Settings):
        return value.safe_dict()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        return _redact_text(value, secrets)
    if isinstance(value, dict):
        return {
            str(k): (
                "[REDACTED]"
                if "api_key" in str(k).lower() or "secret" in str(k).lower()
                else _sanitize_value(v, secrets)
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_value(v, secrets) for v in value]
    return value


class StructuredJsonFormatter(logging.Formatter):
    """JSON log formatter that automatically redacts configured secrets."""

    def __init__(self, secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def add_secret(self, secret: str | None) -> None:
        """Register an additional secret string for redaction."""
        if secret and secret not in self._secrets:
            self._secrets = (*self._secrets, secret)

    def format(self, record: logging.LogRecord) -> str:
        message = _redact_text(record.getMessage(), self._secrets)
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }
        for key, value in record.__dict__.items():
            if key in _STANDARD_LOG_ATTRS or key.startswith("_"):
                continue
            if "api_key" in key.lower() or "secret" in key.lower():
                payload[key] = "[REDACTED]"
            else:
                payload[key] = _sanitize_value(value, self._secrets)

        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            payload["exception"] = _redact_text(exc_text, self._secrets)

        return json.dumps(payload, default=str)


_GLOBAL_FORMATTER = StructuredJsonFormatter()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache global Settings instance, registering any API key for redaction."""
    settings = Settings()
    if settings.GEMINI_API_KEY is not None:
        _GLOBAL_FORMATTER.add_secret(settings.GEMINI_API_KEY.get_secret_value())
    return settings


def register_secret_for_redaction(secret: SecretStr | str | None) -> None:
    """Explicitly register a secret value so loggers never emit it."""
    if isinstance(secret, SecretStr):
        _GLOBAL_FORMATTER.add_secret(secret.get_secret_value())
    elif isinstance(secret, str):
        _GLOBAL_FORMATTER.add_secret(secret)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a structured JSON logger with automatic secret redaction."""
    try:
        settings = get_settings()
        if settings.GEMINI_API_KEY is not None:
            _GLOBAL_FORMATTER.add_secret(settings.GEMINI_API_KEY.get_secret_value())
    except Exception:
        pass

    logger = logging.getLogger(name)
    if not any(getattr(h, "_fraudshield_handler", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_GLOBAL_FORMATTER)
        handler._fraudshield_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)
    return logger
