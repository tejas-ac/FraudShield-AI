"""SQLAlchemy 2.0 ORM models for transactions, investigation cases, and audit logs."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import BigInteger, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware current UTC timestamp."""
    return datetime.now(UTC)


def new_uuid_str() -> str:
    """Generate a canonical UUID4 string primary key."""
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    """Declarative base class for all FraudShield AI persistence tables."""


class TransactionRecord(Base):
    """Persisted real-time scored transaction record (`transactions`)."""

    __tablename__ = "transactions"
    __table_args__ = (
        Index("ix_transactions_decision_created_at", "decision", "created_at"),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=new_uuid_str
    )
    external_txn_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True, index=True
    )
    account_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    merchant: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(128), nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    unix_time: Mapped[int] = mapped_column(BigInteger, nullable=False, index=True)
    raw_payload_json: Mapped[str] = mapped_column(Text, nullable=False)

    fraud_prob: Mapped[float] = mapped_column(Float, nullable=False)
    ae_anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    ae_anomaly_zscore: Mapped[float] = mapped_column(Float, nullable=False)
    model_scores_json: Mapped[str] = mapped_column(Text, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    shap_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    true_label: Mapped[int | None] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )

    investigation_case: Mapped[InvestigationCase | None] = relationship(
        "InvestigationCase",
        back_populates="transaction",
        uselist=False,
        cascade="all, delete-orphan",
    )


class InvestigationCase(Base):
    """Analyst alert queue case created for REVIEW and BLOCK transactions (`investigation_cases`)."""

    __tablename__ = "investigation_cases"
    __table_args__ = (
        Index("ix_cases_status_priority", "status", "priority_score"),
    )

    case_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=new_uuid_str
    )
    txn_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("transactions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="OPEN", index=True
    )
    priority_score: Mapped[float] = mapped_column(
        Float, nullable=False, index=True
    )
    assigned_analyst: Mapped[str | None] = mapped_column(
        String(128), nullable=True
    )
    analyst_notes: Mapped[str] = mapped_column(
        Text, nullable=False, default=""
    )
    ai_brief_json: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    transaction: Mapped[TransactionRecord] = relationship(
        "TransactionRecord",
        back_populates="investigation_case",
    )


class AuditLog(Base):
    """Immutable audit log trail for transaction, case, and report events (`audit_logs`)."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    entity_type: Mapped[str] = mapped_column(
        String(32), nullable=False, index=True
    )
    entity_id: Mapped[str] = mapped_column(
        String(64), nullable=False, index=True
    )
    action: Mapped[str] = mapped_column(
        String(64), nullable=False
    )
    actor: Mapped[str] = mapped_column(
        String(128), nullable=False, default="system"
    )
    details_json: Mapped[str] = mapped_column(
        Text, nullable=False, default="{}"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )
