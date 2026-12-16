"""Strict Pydantic v2 request and response schemas for the FraudShield AI FastAPI service."""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.data.schemas import hash_account_id

DecisionTier = Literal["APPROVE", "REVIEW", "BLOCK"]
CaseStatus = Literal["OPEN", "UNDER_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE"]

MAX_TRANSACTION_AMOUNT: float = 1_000_000_000.0
MAX_UNIX_TIME: int = 4_102_444_800  # 2100-01-01T00:00:00Z
MAX_CITY_POPULATION: int = 100_000_000

_CARD_DIGITS_PATTERN: re.Pattern[str] = re.compile(r"^\d{13,19}$")


def _ensure_finite_float(value: Any, field_name: str) -> float:
    """Validate that `value` is a finite numeric float and not a boolean."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be a finite number, not boolean or null.")
    if isinstance(value, (int, float)):
        fval = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must not be empty.")
        try:
            fval = float(stripped)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a valid finite number.") from exc
    else:
        raise ValueError(f"{field_name} must be a finite numeric value.")

    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite (NaN/Inf rejected).")
    return fval


def _ensure_finite_int(value: Any, field_name: str) -> int:
    """Validate that `value` is a finite integer (no booleans, NaN, Inf, or fractional floats)."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be an integer, not boolean or null.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{field_name} must be a finite exact integer.")
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must not be empty.")
        try:
            return int(stripped)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a valid integer.") from exc
    raise ValueError(f"{field_name} must be an integer.")


class UserHistoryItem(BaseModel):
    """Validated prior transaction record supplied for stateless online velocity computation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    unix_time: int
    amount: float
    merchant: str | None = Field(default=None, max_length=255)
    merch_lat: float | None = None
    merch_long: float | None = None
    event_timestamp: str | None = Field(default=None, max_length=64)

    @field_validator("unix_time", mode="before")
    @classmethod
    def _validate_unix_time(cls, v: Any) -> int:
        ival = _ensure_finite_int(v, "user_history.unix_time")
        if ival < 0 or ival > MAX_UNIX_TIME:
            raise ValueError(f"user_history.unix_time must be in [0, {MAX_UNIX_TIME}].")
        return ival

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, v: Any) -> float:
        fval = _ensure_finite_float(v, "user_history.amount")
        if fval <= 0.0 or fval > MAX_TRANSACTION_AMOUNT:
            raise ValueError(
                f"user_history.amount must be > 0 and <= {MAX_TRANSACTION_AMOUNT:g}."
            )
        return fval

    @field_validator("merch_lat", mode="before")
    @classmethod
    def _validate_merch_lat(cls, v: Any) -> float | None:
        if v is None:
            return None
        fval = _ensure_finite_float(v, "user_history.merch_lat")
        if not (-90.0 <= fval <= 90.0):
            raise ValueError("user_history.merch_lat must be within [-90, 90].")
        return fval

    @field_validator("merch_long", mode="before")
    @classmethod
    def _validate_merch_long(cls, v: Any) -> float | None:
        if v is None:
            return None
        fval = _ensure_finite_float(v, "user_history.merch_long")
        if not (-180.0 <= fval <= 180.0):
            raise ValueError("user_history.merch_long must be within [-180, 180].")
        return fval


class TransactionInput(BaseModel):
    """Strict input contract for real-time Sparkov transaction scoring (`extra='forbid'`)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    account_id: str = Field(..., min_length=1, max_length=64)
    merchant: str = Field(..., min_length=1, max_length=255)
    category: str = Field(..., min_length=1, max_length=128)
    amount: float
    unix_time: int
    lat: float
    long: float
    merch_lat: float
    merch_long: float
    city_pop: int
    dob: str = Field(..., min_length=10, max_length=32)

    gender: str | None = Field(default=None, max_length=16)
    state: str | None = Field(default=None, max_length=16)
    zip: str | None = Field(default=None, max_length=32)
    event_timestamp: str | None = Field(default=None, max_length=64)
    external_txn_id: str | None = Field(default=None, max_length=128)
    true_label: Literal[0, 1] | None = None
    user_history: list[UserHistoryItem] | None = Field(default=None, max_length=5000)
    merchant_recent_count_24h: int = Field(default=0)
    explain: bool = Field(default=True)

    @field_validator("account_id", mode="before")
    @classmethod
    def _validate_and_hash_account_id(cls, v: Any) -> str:
        """Hash any raw 13-19 digit card-like numeric string automatically."""
        if v is None or isinstance(v, bool):
            raise ValueError("account_id must be a non-empty string.")
        if isinstance(v, int):
            raw_str = str(v)
        elif isinstance(v, str):
            raw_str = v.strip()
        else:
            raise ValueError("account_id must be a string.")

        if not raw_str:
            raise ValueError("account_id must not be empty.")

        compact_digits = re.sub(r"[\s-]+", "", raw_str)
        if _CARD_DIGITS_PATTERN.fullmatch(compact_digits):
            return hash_account_id(compact_digits)
        return raw_str

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, v: Any) -> float:
        fval = _ensure_finite_float(v, "amount")
        if fval <= 0.0:
            raise ValueError("amount must be strictly greater than 0.")
        if fval > MAX_TRANSACTION_AMOUNT:
            raise ValueError(f"amount exceeds maximum allowed limit ({MAX_TRANSACTION_AMOUNT:g}).")
        return fval

    @field_validator("unix_time", mode="before")
    @classmethod
    def _validate_unix_time(cls, v: Any) -> int:
        ival = _ensure_finite_int(v, "unix_time")
        if ival < 0 or ival > MAX_UNIX_TIME:
            raise ValueError(f"unix_time must be in [0, {MAX_UNIX_TIME}].")
        return ival

    @field_validator("lat", "merch_lat", mode="before")
    @classmethod
    def _validate_latitude(cls, v: Any, info: Any) -> float:
        fval = _ensure_finite_float(v, str(info.field_name))
        if not (-90.0 <= fval <= 90.0):
            raise ValueError(f"{info.field_name} must be within [-90.0, 90.0].")
        return fval

    @field_validator("long", "merch_long", mode="before")
    @classmethod
    def _validate_longitude(cls, v: Any, info: Any) -> float:
        fval = _ensure_finite_float(v, str(info.field_name))
        if not (-180.0 <= fval <= 180.0):
            raise ValueError(f"{info.field_name} must be within [-180.0, 180.0].")
        return fval

    @field_validator("city_pop", mode="before")
    @classmethod
    def _validate_city_pop(cls, v: Any) -> int:
        ival = _ensure_finite_int(v, "city_pop")
        if ival < 0 or ival > MAX_CITY_POPULATION:
            raise ValueError(f"city_pop must be in [0, {MAX_CITY_POPULATION}].")
        return ival

    @field_validator("dob", mode="before")
    @classmethod
    def _validate_dob(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("dob must be an ISO-8601 YYYY-MM-DD date string.")
        cleaned = v.strip()
        if len(cleaned) < 10:
            raise ValueError("dob must be formatted as YYYY-MM-DD.")
        try:
            parsed = date.fromisoformat(cleaned[:10])
        except ValueError as exc:
            raise ValueError("dob must be a valid ISO-8601 YYYY-MM-DD date.") from exc
        if parsed.year < 1900 or parsed.year > 2100:
            raise ValueError("dob year must be between 1900 and 2100.")
        return parsed.isoformat()

    @field_validator("true_label", mode="before")
    @classmethod
    def _validate_true_label(cls, v: Any) -> int | None:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("true_label must be integer 0 or 1, not boolean.")
        ival = _ensure_finite_int(v, "true_label")
        if ival not in (0, 1):
            raise ValueError("true_label must be 0 or 1.")
        return ival

    @field_validator("merchant_recent_count_24h", mode="before")
    @classmethod
    def _validate_merchant_recent_count(cls, v: Any) -> int:
        ival = _ensure_finite_int(v, "merchant_recent_count_24h")
        if ival < 0 or ival > 10_000_000:
            raise ValueError("merchant_recent_count_24h must be in [0, 10000000].")
        return ival

    def to_raw_transaction_dict(self) -> dict[str, Any]:
        """Extract the clean raw transaction dictionary expected by `OnlineFeatureTransformer`."""
        payload: dict[str, Any] = {
            "account_id": self.account_id,
            "merchant": self.merchant,
            "category": self.category,
            "amount": self.amount,
            "unix_time": self.unix_time,
            "lat": self.lat,
            "long": self.long,
            "merch_lat": self.merch_lat,
            "merch_long": self.merch_long,
            "city_pop": self.city_pop,
            "dob": self.dob,
        }
        if self.gender is not None:
            payload["gender"] = self.gender
        if self.state is not None:
            payload["state"] = self.state
        if self.zip is not None:
            payload["zip"] = self.zip
        if self.event_timestamp is not None:
            payload["event_timestamp"] = self.event_timestamp
        return payload

    def to_history_list(self) -> list[dict[str, Any]] | None:
        """Convert validated `user_history` items to plain dicts for `FraudEnsembleScorer`."""
        if self.user_history is None:
            return None
        return [item.model_dump(exclude_none=True) for item in self.user_history]


class DecisionThresholds(BaseModel):
    """Frozen 3-tier decision thresholds (`review` and `block`)."""

    review: float = Field(..., ge=0.0, le=1.0)
    block: float = Field(..., ge=0.0, le=1.0)


class ModelComponentScores(BaseModel):
    """Individual calibrated probabilities from each gradient booster in the hybrid ensemble."""

    lgbm: float = Field(..., ge=0.0, le=1.0)
    xgb: float = Field(..., ge=0.0, le=1.0)
    catboost: float = Field(..., ge=0.0, le=1.0)


class ShapDriverItem(BaseModel):
    """Single TreeSHAP feature attribution entry."""

    feature: str
    label: str
    feature_value: float | int | str | None = None
    shap_value: float
    direction: Literal["INCREASES_RISK", "REDUCES_RISK"]


class ShapExplanationPayload(BaseModel):
    """TreeSHAP explanation structure returned for single-transaction scoring."""

    base_value: float
    prediction_margin: float
    top_risk_drivers: list[ShapDriverItem]
    top_mitigating_factors: list[ShapDriverItem]
    explain_latency_ms: float


class PredictionResponse(BaseModel):
    """Real-time scoring response returned by `POST /predict` and batch items."""

    txn_id: str
    external_txn_id: str | None = None
    account_id: str
    merchant: str
    category: str
    amount: float
    unix_time: int
    fraud_prob: float = Field(..., ge=0.0, le=1.0)
    decision: DecisionTier
    thresholds: DecisionThresholds
    ae_anomaly_score: float
    ae_anomaly_zscore: float
    model_scores: ModelComponentScores
    explanation: ShapExplanationPayload | dict[str, Any] | None = None
    case_id: str | None = None
    latency_ms: float
    true_label: int | None = None
    created_at: datetime


class BatchPredictionRequest(BaseModel):
    """Batch scoring request capped strictly at 500 transactions per call."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    transactions: list[TransactionInput] = Field(..., min_length=1, max_length=500)
    explain: bool = Field(
        default=False,
        description="Compute TreeSHAP explanations for every transaction in the batch.",
    )


class BatchPredictionResponse(BaseModel):
    """Aggregated summary and per-transaction results for `POST /predict/batch`."""

    total_scored: int
    approved_count: int
    review_count: int
    blocked_count: int
    cases_created: int
    batch_latency_ms: float
    results: list[PredictionResponse]


class CaseSummary(BaseModel):
    """Analyst investigation case view joining `InvestigationCase` and `TransactionRecord`."""

    case_id: str
    txn_id: str
    external_txn_id: str | None = None
    status: CaseStatus
    priority_score: float
    assigned_analyst: str | None = None
    analyst_notes: str = ""
    account_id: str
    merchant: str
    category: str
    amount: float
    unix_time: int
    fraud_prob: float = Field(..., ge=0.0, le=1.0)
    decision: DecisionTier
    ae_anomaly_score: float
    ae_anomaly_zscore: float
    model_scores: dict[str, float] | None = None
    shap_explanation: dict[str, Any] | None = None
    ai_brief: dict[str, Any] | None = None
    true_label: int | None = None
    created_at: datetime
    updated_at: datetime


class CaseUpdateRequest(BaseModel):
    """Analyst status and notes update payload (`PATCH /cases/{case_id}`)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: CaseStatus
    assigned_analyst: str | None = Field(default=None, max_length=128)
    analyst_notes: str | None = Field(default=None, max_length=4000)
    actor: str = Field(default="analyst", min_length=1, max_length=128)


class AnalyticsSummaryResponse(BaseModel):
    """Operational telemetry and queue summary for the FraudShield AI dashboard."""

    dataset: str
    total_transactions: int
    approve_count: int
    review_count: int
    block_count: int
    alert_rate: float
    mean_fraud_prob: float
    mean_latency_ms: float
    open_cases_count: int
    under_review_cases_count: int
    confirmed_fraud_cases_count: int
    false_positive_cases_count: int
    decision_thresholds: DecisionThresholds
    recent_decisions_breakdown: dict[str, int] = Field(default_factory=dict)
    drift_summary: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Liveness and readiness payload returned by `GET /health`."""

    status: Literal["healthy", "degraded"]
    dataset: str
    database_ok: bool
    scorer_loaded: bool
    shap_explainer_loaded: bool
    decision_thresholds: DecisionThresholds | None = None
    timestamp_utc: datetime
