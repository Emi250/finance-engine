"""SQLAlchemy 2.0 declarative models for all persistence tables.

Maps SPEC.md §4 (Raw data, Computed scores, Tracking) to async-ready tables.
Pydantic schemas with overlapping names (LayerScore, Decision) live in
`src/scoring/base.py` and are intentionally distinct — DB rows persist
denormalized snapshots, Pydantic models cross module boundaries.
"""

from __future__ import annotations

import uuid as _uuid
from datetime import date as _date
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# JSONB stays JSONB on Postgres (prod), but falls back to JSON on SQLite so the
# test fixture can run `Base.metadata.create_all` on an in-memory DB without
# needing a Postgres instance. The variant is transparent on Postgres.
_JSONB = JSONB().with_variant(JSON(), "sqlite")

# BigInteger primary keys with autoincrement work natively on Postgres (SERIAL
# under the hood), but SQLite only autoincrements `INTEGER PRIMARY KEY`. The
# variant keeps prod on BIGINT while letting the test fixture roll forward ids.
_BIGINT_AUTOINC = BigInteger().with_variant(Integer(), "sqlite")

# UUID is native on Postgres; on SQLite we round-trip via CHAR(36) using
# SQLAlchemy 2.0's cross-dialect `Uuid` type, which converts uuid.UUID ↔ str
# transparently so the test fixture can use sqlite+aiosqlite without any
# manual TypeDecorator. Postgres still uses the native `UUID` representation.
_UUID = Uuid(as_uuid=True).with_variant(UUID(as_uuid=True), "postgresql")


class Base(DeclarativeBase):
    pass


# =====================================================================
# Enums
# =====================================================================


class LayerType(StrEnum):
    MACRO = "macro"
    SELECTION = "selection"
    TIMING = "timing"


class ActionType(StrEnum):
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    ACCUMULATE = "ACCUMULATE"
    HOLD = "HOLD"
    TRIM = "TRIM"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"


class InsiderTxnType(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class AnalystActionType(StrEnum):
    UPGRADE = "upgrade"
    DOWNGRADE = "downgrade"
    INITIATE = "initiate"
    REITERATE = "reiterate"


class DecisionSource(StrEnum):
    """Where a decision snapshot originated.

    SCHEDULED rows come from the cron-driven watchlist job and are the only
    inputs the delta query considers — keeps interactive dashboard hits
    (which write ON_DEMAND) from polluting the alert trigger.
    """

    SCHEDULED = "SCHEDULED"
    ON_DEMAND = "ON_DEMAND"


class AlertType(StrEnum):
    NEW_STRONG_SIGNAL = "NEW_STRONG_SIGNAL"
    SIGNIFICANT_SCORE_CHANGE = "SIGNIFICANT_SCORE_CHANGE"
    STOP_LOSS_TRIGGERED = "STOP_LOSS_TRIGGERED"
    ACTION_THRESHOLD_CROSSED = "ACTION_THRESHOLD_CROSSED"


class AlertSeverity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    NORMAL = "NORMAL"


class AlertStatus(StrEnum):
    PENDING = "PENDING"
    SENT = "SENT"
    FAILED = "FAILED"
    SKIPPED_DEDUP = "SKIPPED_DEDUP"
    SKIPPED_NO_CONFIG = "SKIPPED_NO_CONFIG"


# =====================================================================
# Raw data
# =====================================================================


class MacroIndicator(Base):
    __tablename__ = "macro_indicators"

    date: Mapped[_date] = mapped_column(Date, primary_key=True)
    indicator: Mapped[str] = mapped_column(String(64), primary_key=True)
    source: Mapped[str] = mapped_column(String(32), primary_key=True)
    value: Mapped[float] = mapped_column(Numeric(20, 6), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Price(Base):
    __tablename__ = "prices"

    ticker: Mapped[str] = mapped_column(String(16), primary_key=True)
    date: Mapped[_date] = mapped_column(Date, primary_key=True)
    source: Mapped[str] = mapped_column(String(32), primary_key=True)
    open: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    high: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    low: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    close: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False)

    __table_args__ = (Index("ix_prices_ticker_date", "ticker", "date"),)


class InsiderTransaction(Base):
    __tablename__ = "insider_transactions"

    id: Mapped[int] = mapped_column(_BIGINT_AUTOINC, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False)
    date: Mapped[_date] = mapped_column(Date, nullable=False)
    insider_name: Mapped[str] = mapped_column(String(128), nullable=False)
    role: Mapped[str | None] = mapped_column(String(64))
    transaction_type: Mapped[InsiderTxnType] = mapped_column(
        SAEnum(InsiderTxnType, name="insider_txn_type"), nullable=False
    )
    shares: Mapped[int] = mapped_column(BigInteger, nullable=False)
    price: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    value: Mapped[Decimal] = mapped_column(Numeric(22, 2), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_insider_txn_ticker_date", "ticker", "date"),
        UniqueConstraint(
            "ticker",
            "date",
            "insider_name",
            "transaction_type",
            "shares",
            "price",
            name="uq_insider_txn_natural",
        ),
    )


class AnalystRating(Base):
    __tablename__ = "analyst_ratings"

    id: Mapped[int] = mapped_column(_BIGINT_AUTOINC, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False)
    date: Mapped[_date] = mapped_column(Date, nullable=False)
    firm: Mapped[str] = mapped_column(String(128), nullable=False)
    analyst: Mapped[str | None] = mapped_column(String(128))
    action: Mapped[AnalystActionType] = mapped_column(
        SAEnum(AnalystActionType, name="analyst_action_type"), nullable=False
    )
    price_target: Mapped[Decimal | None] = mapped_column(Numeric(18, 6))
    prev_target: Mapped[Decimal | None] = mapped_column(Numeric(18, 6))
    accuracy_score: Mapped[float | None] = mapped_column(Numeric(6, 4))

    __table_args__ = (Index("ix_analyst_ratings_ticker_date", "ticker", "date"),)


class EarningsEstimate(Base):
    __tablename__ = "earnings_estimates"

    ticker: Mapped[str] = mapped_column(String(16), primary_key=True)
    period: Mapped[str] = mapped_column(String(16), primary_key=True)  # e.g. "2026Q1"
    estimate_eps: Mapped[float | None] = mapped_column(Numeric(12, 4))
    actual_eps: Mapped[float | None] = mapped_column(Numeric(12, 4))
    revisions_up_30d: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    revisions_down_30d: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class NewsArticle(Base):
    __tablename__ = "news_articles"

    id: Mapped[int] = mapped_column(_BIGINT_AUTOINC, primary_key=True, autoincrement=True)
    ticker: Mapped[str | None] = mapped_column(String(16))  # null for macro/market-wide news
    date: Mapped[_date] = mapped_column(Date, nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    url: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)
    sentiment_score: Mapped[float | None] = mapped_column(Numeric(5, 4))
    claude_summary: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("ix_news_articles_ticker_date", "ticker", "date"),)


class OptionsMetric(Base):
    __tablename__ = "options_metrics"

    ticker: Mapped[str] = mapped_column(String(16), primary_key=True)
    date: Mapped[_date] = mapped_column(Date, primary_key=True)
    put_call_ratio: Mapped[float | None] = mapped_column(Numeric(8, 4))
    iv_rank: Mapped[float | None] = mapped_column(Numeric(6, 4))
    skew_25d: Mapped[float | None] = mapped_column(Numeric(8, 4))
    gex: Mapped[float | None] = mapped_column(Numeric(22, 2))  # gamma exposure (notional)


class OnchainMetric(Base):
    __tablename__ = "onchain_metrics"

    ticker: Mapped[str] = mapped_column(String(16), primary_key=True)
    date: Mapped[_date] = mapped_column(Date, primary_key=True)
    metric: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[float] = mapped_column(Numeric(24, 8), nullable=False)


# =====================================================================
# Computed scores (snapshot by date)
# =====================================================================


class LayerScore(Base):
    __tablename__ = "layer_scores"

    id: Mapped[int] = mapped_column(_BIGINT_AUTOINC, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False)
    layer: Mapped[LayerType] = mapped_column(SAEnum(LayerType, name="layer_type"), nullable=False)
    date: Mapped[_date] = mapped_column(Date, nullable=False)
    score: Mapped[float] = mapped_column(Numeric(5, 4), nullable=False)
    pillars_json: Mapped[dict[str, Any]] = mapped_column(
        _JSONB, nullable=False, server_default=text("'{}'")
    )
    regime: Mapped[str | None] = mapped_column(String(32))  # only populated for layer="macro"
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("ticker", "layer", "date", name="uq_layer_scores_ticker_layer_date"),
        Index("ix_layer_scores_ticker_date", "ticker", "date"),
    )


class Decision(Base):
    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(_BIGINT_AUTOINC, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False)
    date: Mapped[_date] = mapped_column(Date, nullable=False)
    total_score: Mapped[float] = mapped_column(Numeric(5, 4), nullable=False)
    # Per-layer scores broken out for fast delta queries. Numeric(5,4) fits the
    # -3.0 Layer-2 elimination sentinel.
    layer1_score: Mapped[float | None] = mapped_column(Numeric(5, 4))
    layer2_score: Mapped[float | None] = mapped_column(Numeric(5, 4))
    layer3_score: Mapped[float | None] = mapped_column(Numeric(5, 4))
    # Map of pillar_name -> score across all layers; mirrors layers_json but
    # in a delta-friendly shape (one flat dict).
    pillar_scores: Mapped[dict[str, Any]] = mapped_column(
        _JSONB, nullable=False, server_default=text("'{}'")
    )
    action: Mapped[ActionType] = mapped_column(
        SAEnum(ActionType, name="action_type"), nullable=False
    )
    # Action *before* the SPEC §11 risk overlay ran. Nullable for back-compat
    # with rows created before this column existed.
    pre_overlay_action: Mapped[ActionType | None] = mapped_column(
        SAEnum(ActionType, name="action_type"),
    )
    position_size: Mapped[float] = mapped_column(Numeric(6, 2), nullable=False)  # % of portfolio
    confidence: Mapped[float | None] = mapped_column(Numeric(4, 3))
    pillars_active: Mapped[int | None] = mapped_column(Integer)
    # Current price at decision time — the anchor for outcome tracking.
    entry_price: Mapped[float | None] = mapped_column(Numeric(18, 6))
    reasoning_md: Mapped[str | None] = mapped_column(Text)
    layers_json: Mapped[dict[str, Any]] = mapped_column(
        _JSONB, nullable=False, server_default=text("'{}'")
    )
    timing_plan_json: Mapped[dict[str, Any] | None] = mapped_column(_JSONB)
    risk_overrides: Mapped[list[dict[str, Any]]] = mapped_column(
        _JSONB, nullable=False, server_default=text("'[]'")
    )
    claude_overrides: Mapped[list[str]] = mapped_column(
        _JSONB, nullable=False, server_default=text("'[]'")
    )
    raw_signals: Mapped[dict[str, Any]] = mapped_column(
        _JSONB, nullable=False, server_default=text("'{}'")
    )
    portfolio_snapshot: Mapped[dict[str, Any]] = mapped_column(
        _JSONB, nullable=False, server_default=text("'{}'")
    )
    app_version: Mapped[str | None] = mapped_column(String(32))
    source: Mapped[DecisionSource] = mapped_column(
        SAEnum(DecisionSource, name="decision_source"),
        nullable=False,
        server_default=text("'ON_DEMAND'"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    outcomes: Mapped[list[PredictionOutcome]] = relationship(
        back_populates="decision", cascade="all, delete-orphan"
    )

    # Note: no UniqueConstraint(ticker, date) — multiple snapshots per day are
    # required to support delta detection (compare new vs latest previous).
    __table_args__ = (
        Index("ix_decisions_ticker_date", "ticker", "date"),
        Index("ix_decisions_ticker_created_at", "ticker", "created_at"),
    )


# =====================================================================
# Tracking
# =====================================================================


class PredictionOutcome(Base):
    __tablename__ = "predictions_outcomes"

    id: Mapped[int] = mapped_column(_BIGINT_AUTOINC, primary_key=True, autoincrement=True)
    decision_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("decisions.id", ondelete="CASCADE"),
        nullable=False,
    )
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    days_elapsed: Mapped[int] = mapped_column(Integer, nullable=False)
    return_pct: Mapped[float] = mapped_column(Numeric(8, 4), nullable=False)
    vs_benchmark_pct: Mapped[float] = mapped_column(Numeric(8, 4), nullable=False)
    hit: Mapped[bool] = mapped_column(Boolean, nullable=False)

    decision: Mapped[Decision] = relationship(back_populates="outcomes")

    __table_args__ = (
        UniqueConstraint("decision_id", "days_elapsed", name="uq_outcomes_decision_days"),
        Index("ix_outcomes_decision", "decision_id"),
    )


class Alert(Base):
    """Outbound alert row — one per decision-trigger after de-dup.

    Created by `evaluate_and_enqueue_alerts` in status=PENDING, mutated to
    SENT/FAILED by `process_pending_alerts` once the Telegram dispatcher
    runs. SKIPPED_DEDUP and SKIPPED_NO_CONFIG are inserted directly
    (never PENDING) and exist purely for the audit trail.
    """

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(_BIGINT_AUTOINC, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False)
    decision_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("decisions.id"),  # NO CASCADE — preserve audit trail
        nullable=False,
    )
    alert_type: Mapped[AlertType] = mapped_column(
        SAEnum(AlertType, name="alert_type"), nullable=False
    )
    severity: Mapped[AlertSeverity] = mapped_column(
        SAEnum(AlertSeverity, name="alert_severity"), nullable=False
    )
    payload: Mapped[dict[str, Any]] = mapped_column(
        _JSONB, nullable=False, server_default=text("'{}'")
    )
    status: Mapped[AlertStatus] = mapped_column(
        SAEnum(AlertStatus, name="alert_status"),
        nullable=False,
        server_default=text("'PENDING'"),
    )
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        Index("ix_alerts_ticker_type_created", "ticker", "alert_type", "created_at"),
        Index("ix_alerts_status_created", "status", "created_at"),
    )


class AnalystAccuracy(Base):
    __tablename__ = "analyst_accuracy"

    firm: Mapped[str] = mapped_column(String(128), primary_key=True)
    analyst: Mapped[str] = mapped_column(String(128), primary_key=True)
    last_updated: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    hit_rate_3m: Mapped[float | None] = mapped_column(Numeric(5, 4))
    hit_rate_6m: Mapped[float | None] = mapped_column(Numeric(5, 4))
    hit_rate_12m: Mapped[float | None] = mapped_column(Numeric(5, 4))
    n_predictions: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))


# =====================================================================
# Backtest subsystem (Sprint 7)
# =====================================================================


class BacktestRunRow(Base):
    __tablename__ = "backtest_runs"

    id: Mapped[_uuid.UUID] = mapped_column(_UUID, primary_key=True, default=_uuid.uuid4)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    date_from: Mapped[_date] = mapped_column(Date, nullable=False)
    date_to: Mapped[_date] = mapped_column(Date, nullable=False)
    cadence: Mapped[str] = mapped_column(String(16), nullable=False)
    universe: Mapped[list[str]] = mapped_column(_JSONB, nullable=False)
    weights_version: Mapped[str] = mapped_column(String(64), nullable=False)
    engine_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class BacktestSnapshotRow(Base):
    __tablename__ = "backtest_snapshots"

    id: Mapped[_uuid.UUID] = mapped_column(_UUID, primary_key=True, default=_uuid.uuid4)
    run_id: Mapped[_uuid.UUID] = mapped_column(
        _UUID,
        ForeignKey("backtest_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    as_of_date: Mapped[_date] = mapped_column(Date, nullable=False, index=True)
    decision_input: Mapped[dict[str, Any]] = mapped_column(_JSONB, nullable=False)
    data_quality: Mapped[dict[str, str]] = mapped_column(_JSONB, nullable=False)
    built_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        UniqueConstraint("run_id", "ticker", "as_of_date", name="uq_bt_snap_run_tic_date"),
    )


class BacktestDecisionRow(Base):
    __tablename__ = "backtest_decisions"

    id: Mapped[_uuid.UUID] = mapped_column(_UUID, primary_key=True, default=_uuid.uuid4)
    snapshot_id: Mapped[_uuid.UUID] = mapped_column(
        _UUID,
        ForeignKey("backtest_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    )
    run_id: Mapped[_uuid.UUID] = mapped_column(
        _UUID,
        ForeignKey("backtest_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    as_of_date: Mapped[_date] = mapped_column(Date, nullable=False, index=True)
    layer1_score: Mapped[float] = mapped_column(Numeric(4, 2), nullable=False)
    layer2_score: Mapped[float] = mapped_column(Numeric(4, 2), nullable=False)
    layer3_score: Mapped[float] = mapped_column(Numeric(4, 2), nullable=False)
    total_score: Mapped[float] = mapped_column(Numeric(4, 2), nullable=False)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    pillars: Mapped[dict[str, Any]] = mapped_column(_JSONB, nullable=False)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class BacktestOutcomeRow(Base):
    __tablename__ = "backtest_outcomes"

    id: Mapped[_uuid.UUID] = mapped_column(_UUID, primary_key=True, default=_uuid.uuid4)
    decision_id: Mapped[_uuid.UUID] = mapped_column(
        _UUID,
        ForeignKey("backtest_decisions.id", ondelete="CASCADE"),
        nullable=False,
    )
    run_id: Mapped[_uuid.UUID] = mapped_column(
        _UUID,
        ForeignKey("backtest_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    window_days: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    target_date: Mapped[_date] = mapped_column(Date, nullable=False)
    price_at_entry: Mapped[float] = mapped_column(Numeric(12, 4), nullable=False)
    price_at_target: Mapped[float | None] = mapped_column(Numeric(12, 4), nullable=True)
    spy_return: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    ticker_return: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    alpha: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    hit: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


__all__ = [
    "Base",
    # Enums
    "LayerType",
    "ActionType",
    "InsiderTxnType",
    "AnalystActionType",
    "DecisionSource",
    "AlertType",
    "AlertSeverity",
    "AlertStatus",
    # Raw data
    "MacroIndicator",
    "Price",
    "InsiderTransaction",
    "AnalystRating",
    "EarningsEstimate",
    "NewsArticle",
    "OptionsMetric",
    "OnchainMetric",
    # Computed scores
    "LayerScore",
    "Decision",
    # Tracking
    "PredictionOutcome",
    "AnalystAccuracy",
    # Alerts
    "Alert",
    # Backtest
    "BacktestRunRow",
    "BacktestSnapshotRow",
    "BacktestDecisionRow",
    "BacktestOutcomeRow",
]
