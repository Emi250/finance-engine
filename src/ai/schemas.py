"""Pydantic v2 models for structured AI outputs and inputs (SPEC §4 + §9).

Canonical decision/scoring models (`ActionType`, `TimingPlan`, `EntryStep`,
`Decision`, ...) live in `src/scoring/base.py` to avoid duplication between
the scoring engine and the AI layer. This module re-exports them under the
`src.ai.schemas` namespace and adds AI-layer-specific inputs:

- `MarketEvent` — single calendar event relevant to a ticker (earnings, FOMC,
  CPI, ex-dividend, ...).
- `MarketContext` — snapshot of price/technical/macro state fed to the Tactical
  Timing Advisor (Gemini), as consumed by `format_timing_context` in
  `src/ai/prompts/timing_advisor.py`.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from src.scoring.base import (
    BUY_FAMILY,
    SELL_FAMILY,
    ActionType,
    Decision,
    EntryStep,
    LayerScore,
    PillarScore,
    Signal,
    TimingAdvice,
    TimingPlan,
)


class MarketEvent(BaseModel):
    """A single upcoming calendar event for a ticker.

    Used by the Timing Advisor to defer entries around catalysts (earnings,
    FOMC, CPI, ex-dividend, sector-relevant macro prints).
    """

    name: str  # e.g. "Q3 earnings", "FOMC", "CPI"
    date: date
    days_away: int = Field(ge=0)  # trading days until the event


class MarketContext(BaseModel):
    """Snapshot of market state fed to the Tactical Timing Advisor.

    Field names mirror the placeholders consumed by `format_timing_context`.
    Optional fields (`sma_*`, `rsi_*`, `realized_vol_30d`, `sector_strength`)
    can be omitted when upstream data is unavailable — the prompt instructs
    the model to fall back to `timing_advice="defer_review"` in that case.
    """

    current_price: float = Field(gt=0)
    sma_50: float | None = Field(default=None, gt=0)
    sma_200: float | None = Field(default=None, gt=0)
    support_levels: list[float] = Field(default_factory=list)
    resistance_levels: list[float] = Field(default_factory=list)
    rsi_daily: float | None = Field(default=None, ge=0, le=100)
    rsi_weekly: float | None = Field(default=None, ge=0, le=100)
    realized_vol_30d: float | None = Field(default=None, ge=0)
    vix: float = Field(ge=0)
    sector_strength: float | None = None
    upcoming_events: list[MarketEvent] = Field(default_factory=list)


__all__ = [
    "BUY_FAMILY",
    "SELL_FAMILY",
    "ActionType",
    "Decision",
    "EntryStep",
    "LayerScore",
    "MarketContext",
    "MarketEvent",
    "PillarScore",
    "Signal",
    "TimingAdvice",
    "TimingPlan",
]
