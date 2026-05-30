"""Pydantic models for outcome tracking.

`DecisionOutcome` is the one-per-decision record. It carries three
`OutcomeMetric` rows (D30 / D60 / D90) that the evaluator fills in over
time. The shape is intentionally flat — JSONL on disk, no relational joins.

`hit_threshold_for_action` is the single source of truth for what counts
as a "successful prediction" for each action class. Tuned conservatively:
strong-conviction actions (STRONG_BUY, ACCUMULATE, STRONG_SELL, SELL)
require a ±1% alpha cushion over SPY; plain BUY/TRIM just need to be on
the right side of zero; HOLD is unmeasurable and returns `skip`.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from src.db.models import ActionType


class OutcomeWindow(StrEnum):
    """Evaluation horizon. Numeric value is the day offset from entry."""

    D30 = "D30"
    D60 = "D60"
    D90 = "D90"

    @property
    def days(self) -> int:
        return {"D30": 30, "D60": 60, "D90": 90}[self.value]


def hit_threshold_for_action(action: ActionType) -> tuple[float, str]:
    """Return `(threshold, comparator)` for a given action.

    Comparators:
      - `"gt"` → alpha must be strictly greater than `threshold` (bullish hit).
      - `"lt"` → alpha must be strictly less than `threshold` (bearish hit).
      - `"skip"` → the action is direction-neutral; `hit` stays `None`.

    STRONG_BUY / ACCUMULATE demand at least +1pp alpha — a flat-with-SPY
    outcome doesn't justify the conviction. Plain BUY only needs to beat
    SPY. Mirror image on the sell side. HOLD is unmeasurable.

    REDUCE in the SPEC maps to the `TRIM` enum value used by the engine.
    """
    if action in (ActionType.STRONG_BUY, ActionType.ACCUMULATE):
        return (0.01, "gt")
    if action == ActionType.BUY:
        return (0.0, "gt")
    if action == ActionType.HOLD:
        return (0.0, "skip")
    if action == ActionType.TRIM:
        return (0.0, "lt")
    # SELL, STRONG_SELL — symmetric to BUY/STRONG_BUY on the downside.
    return (-0.01, "lt")


class OutcomeMetric(BaseModel):
    """Per-window measurement.

    `evaluated_at=None` means the window hasn't been filled yet. Once the
    evaluator runs and the price is fetched, all fields are populated
    atomically (any None among `return_pct`/`alpha_pct`/`hit` after
    `evaluated_at` is set means a price was unavailable — `hit` stays
    None for HOLD even when prices are present).
    """

    model_config = ConfigDict(extra="forbid")

    window: OutcomeWindow
    evaluated_at: datetime | None = None
    target_date: date
    actual_trading_date: date | None = None
    price_at_target: Decimal | None = None
    return_pct: float | None = None
    spy_return_pct: float | None = None
    alpha_pct: float | None = None
    hit: bool | None = None
    hit_threshold_used: float


class DecisionOutcome(BaseModel):
    """One row per persisted decision snapshot.

    `decision_timestamp` is the FK to the originating `DBDecision.created_at`.
    The pair `(ticker, decision_timestamp)` uniquely identifies the outcome.

    `pillar_scores_snapshot` is a copy — kept inline so summary aggregations
    don't need to re-join against the DB. `pre_overlay_action` lets us
    separately measure how the deterministic stack would have done without
    the risk overlay's nudges.

    `is_complete=True` when every window has been resolved — either
    successfully evaluated or permanently abandoned (delisted). In the
    abandoned case `final_state="abandoned"`; otherwise it stays
    `"evaluated"`.
    """

    model_config = ConfigDict(extra="forbid")

    ticker: str
    decision_timestamp: datetime
    entry_price: Decimal
    action_at_decision: ActionType
    pre_overlay_action: ActionType
    pillar_scores_snapshot: dict[str, float] = Field(default_factory=dict)
    windows: dict[OutcomeWindow, OutcomeMetric]
    is_complete: bool = False
    final_state: str = "pending"  # "pending" | "evaluated" | "abandoned"


__all__ = [
    "DecisionOutcome",
    "OutcomeMetric",
    "OutcomeWindow",
    "hit_threshold_for_action",
]
