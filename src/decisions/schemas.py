"""Pydantic read models for the decision snapshot + delta API.

`DecisionSnapshotOut` is the wire format for `/decision/latest` and
`/decision/history` — a flat projection of the `decisions` DB row.

`DecisionDelta` is computed against the latest previous snapshot for the
same ticker and carries three boolean flags that downstream alert logic
(SPEC §13) keys off of:

- `is_significant_score_change`: |Δtotal_score| > 0.5 within < 7 days
- `is_new_strong_signal`: crossed into STRONG_BUY/STRONG_SELL
- `action_threshold_crossed`: the discrete action bucket changed

When there is no previous snapshot, `has_previous=False`, all numeric
deltas are `None`, `pillar_deltas` is empty, and only
`is_new_strong_signal` can be True (a fresh STRONG_* decision is itself
a noteworthy event even with no history).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from src.scoring.base import ActionType


class DecisionSnapshotOut(BaseModel):
    """Read model for one persisted `decisions` row."""

    id: int
    ticker: str
    created_at: datetime
    total_score: float
    layer1_score: float | None
    layer2_score: float | None
    layer3_score: float | None
    pillar_scores: dict[str, float]
    action: ActionType
    pre_overlay_action: ActionType | None
    position_size_pct: float
    confidence: float | None
    pillars_active: int | None
    entry_price: float | None
    risk_overrides: list[dict[str, Any]] = Field(default_factory=list)
    raw_signals: dict[str, Any] = Field(default_factory=dict)
    portfolio_snapshot: dict[str, Any] = Field(default_factory=dict)
    reasoning_md: str | None = None
    timing_plan: dict[str, Any] | None = None
    app_version: str | None = None


class PillarDelta(BaseModel):
    """Per-pillar score change between two snapshots."""

    pillar: str
    previous: float
    current: float
    delta: float


class DecisionDelta(BaseModel):
    """Delta between a newly-computed decision and the latest previous snapshot.

    Computed in-memory before the new decision is persisted (so it does not
    compare a decision against itself). Surfaced on `GET /decision` so the
    UI can highlight what changed since the last evaluation.
    """

    ticker: str
    has_previous: bool
    previous_timestamp: datetime | None
    days_since_previous: float | None

    total_score_current: float
    total_score_previous: float | None
    total_score_delta: float | None

    action_current: ActionType
    action_previous: ActionType | None
    action_changed: bool

    pillar_deltas: list[PillarDelta] = Field(default_factory=list)

    # Alert-worthy flags (consumed by the alerts sprint).
    is_significant_score_change: bool  # |Δscore| > 0.5 AND days_since_previous < 7
    is_new_strong_signal: bool  # crossed into STRONG_BUY / STRONG_SELL
    action_threshold_crossed: bool  # action bucket changed (subset of action_changed)


__all__ = ["DecisionDelta", "DecisionSnapshotOut", "PillarDelta"]
