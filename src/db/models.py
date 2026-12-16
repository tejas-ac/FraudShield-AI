"""SQLAlchemy 2.0 ORM models for scored transactions and analyst alert reviews."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for FraudShield AI ORM models."""


class TransactionRecord(Base):
    """Persisted fraud scoring result for a single transaction."""

    __tablename__ = "scored_transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )
    account_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    merchant: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(128), nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    unix_time: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    fraud_prob: Mapped[float] = mapped_column(Float, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    ae_anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    explanation_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    alert: Mapped[AlertReview | None] = relationship(
        back_populates="transaction", uselist=False, cascade="all, delete-orphan"
    )


class AlertReview(Base):
    """Analyst review queue item created for REVIEW or BLOCK decisions."""

    __tablename__ = "alert_reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("scored_transactions.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    status: Mapped[str] = mapped_column(String(32), default="PENDING", index=True, nullable=False)
    analyst_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        nullable=False,
    )

    transaction: Mapped[TransactionRecord] = relationship(back_populates="alert")
