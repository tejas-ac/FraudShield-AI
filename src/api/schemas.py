"""Pydantic v2 request and response schemas for the FraudShield AI API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import DatasetName


class ScoreTransactionRequest(BaseModel):
    """Raw transaction payload for real-time fraud scoring (Sparkov or ULB)."""

    model_config = ConfigDict(extra="allow")

    dataset: DatasetName | None = None
    account_id: str = "ulb_anon"
    merchant: str = "ULB Anonymized Merchant"
    category: str = "ulb_pca"
    amount: float = Field(..., ge=0.0)
    unix_time: int = Field(..., ge=0)
    lat: float = 0.0
    long: float = 0.0
    merch_lat: float = 0.0
    merch_long: float = 0.0
    city_pop: int = 0
    dob: str = "1985-01-01"
    gender: str = "M"
    state: str = "NY"
    zip: str | int = "10001"
    user_history: list[dict[str, Any]] | None = None
    merchant_recent_count_24h: int = Field(0, ge=0)
    explain: bool = True


class ScoreTransactionResponse(BaseModel):
    """Real-time scoring response with 3-tier decision and optional TreeSHAP explanation."""

    transaction_id: int
    fraud_prob: float
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    thresholds: dict[str, float]
    model_scores: dict[str, float]
    ae_anomaly_score: float
    ae_anomaly_zscore: float
    latency_ms: float
    explanation: dict[str, Any] | None = None


class ReviewDecisionRequest(BaseModel):
    """Analyst verdict for a queued alert."""

    status: Literal["CONFIRMED_FRAUD", "FALSE_POSITIVE"]
    analyst_note: str | None = None


class AlertItemResponse(BaseModel):
    """Alert queue item joined with transaction details."""

    alert_id: int
    transaction_id: int
    status: str
    analyst_note: str | None
    updated_at: datetime
    account_id: str
    merchant: str
    category: str
    amount: float
    unix_time: int
    fraud_prob: float
    decision: str
    explanation: dict[str, Any] | None = None


class CopilotExplainRequest(BaseModel):
    """Request for Gemini Copilot case summary (either transaction_id or raw payload)."""

    transaction_id: int | None = None
    transaction: dict[str, Any] | None = None
    scoring_result: dict[str, Any] | None = None


class CopilotExplainResponse(BaseModel):
    """Structured analyst case summary from FraudCopilot."""

    summary: str
    recommended_action: str
    key_factors: list[str]
    provider: str
