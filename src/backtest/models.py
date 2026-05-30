"""Pydantic + Enum models for the backtest subsystem.

These are the wire/in-memory shapes. SQLAlchemy ORM classes live in
`src.db.models` and translate to/from these via explicit serializers.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BacktestCadence(StrEnum):
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class BacktestRunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class DataQualityStatus(StrEnum):
    OK = "ok"
    MISSING = "missing"
    STUB = "stub"


class BacktestRunSpec(BaseModel):
    """User-supplied parameters that define a run."""

    model_config = ConfigDict(frozen=True)

    date_from: date
    date_to: date
    cadence: BacktestCadence
    universe: list[str] = Field(min_length=1)
    name: str | None = None
    weights_override_path: str | None = None

    @model_validator(mode="after")
    def _from_lte_to(self) -> BacktestRunSpec:
        if self.date_from > self.date_to:
            raise ValueError("date_from must be <= date_to")
        return self


class BacktestRunMeta(BaseModel):
    """A persisted run row, returned by the store."""

    id: UUID
    started_at: datetime
    finished_at: datetime | None
    date_from: date
    date_to: date
    cadence: BacktestCadence
    universe: list[str]
    weights_version: str
    engine_version: str | None
    status: BacktestRunStatus
    notes: str | None


class BacktestSnapshotPayload(BaseModel):
    """Single snapshot row, mirrors the table 1:1."""

    id: UUID | None = None
    run_id: UUID
    ticker: str
    as_of_date: date
    decision_input: dict[str, Any]
    data_quality: dict[str, DataQualityStatus]
    built_at: datetime


class BacktestDecisionPayload(BaseModel):
    id: UUID | None = None
    snapshot_id: UUID
    run_id: UUID
    ticker: str
    as_of_date: date
    layer1_score: float
    layer2_score: float
    layer3_score: float
    total_score: float
    action: str
    pillars: dict[str, Any]
    decided_at: datetime


class BacktestOutcomePayload(BaseModel):
    id: UUID | None = None
    decision_id: UUID
    run_id: UUID
    window_days: int
    target_date: date
    price_at_entry: float
    price_at_target: float | None
    spy_return: float | None
    ticker_return: float | None
    alpha: float | None
    hit: bool | None
    truncated: bool
