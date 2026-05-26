"""Unit tests for `src.ai.schemas`."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError
from src.ai.schemas import (
    BUY_FAMILY,
    SELL_FAMILY,
    ActionType,
    EntryStep,
    MarketContext,
    MarketEvent,
    TimingPlan,
)

# ===== Re-exports stay aligned with src.scoring.base =====


def test_reexports_are_the_same_objects_as_scoring_base() -> None:
    from src.scoring.base import (
        BUY_FAMILY as B,
    )
    from src.scoring.base import (
        SELL_FAMILY as S,
    )
    from src.scoring.base import (
        ActionType as A,
    )
    from src.scoring.base import (
        EntryStep as E,
    )
    from src.scoring.base import (
        TimingPlan as T,
    )

    assert ActionType is A
    assert EntryStep is E
    assert TimingPlan is T
    assert BUY_FAMILY is B
    assert SELL_FAMILY is S


# ===== MarketEvent =====


def test_market_event_valid() -> None:
    e = MarketEvent(name="Q3 earnings", date=date(2026, 8, 27), days_away=4)
    assert e.name == "Q3 earnings"
    assert e.days_away == 4


def test_market_event_rejects_negative_days_away() -> None:
    with pytest.raises(ValidationError):
        MarketEvent(name="x", date=date(2026, 1, 1), days_away=-1)


# ===== MarketContext =====


def test_market_context_minimal_required_fields() -> None:
    ctx = MarketContext(current_price=180.5, vix=14.2)

    assert ctx.current_price == 180.5
    assert ctx.vix == 14.2
    # Defaults for optional fields
    assert ctx.sma_50 is None
    assert ctx.sma_200 is None
    assert ctx.support_levels == []
    assert ctx.resistance_levels == []
    assert ctx.rsi_daily is None
    assert ctx.realized_vol_30d is None
    assert ctx.sector_strength is None
    assert ctx.upcoming_events == []


def test_market_context_full() -> None:
    ctx = MarketContext(
        current_price=185.0,
        sma_50=180.0,
        sma_200=160.0,
        support_levels=[175.0, 168.0],
        resistance_levels=[195.0],
        rsi_daily=58.0,
        rsi_weekly=52.0,
        realized_vol_30d=0.28,
        vix=16.0,
        sector_strength=0.15,
        upcoming_events=[MarketEvent(name="FOMC", date=date(2026, 6, 17), days_away=23)],
    )

    assert ctx.support_levels == [175.0, 168.0]
    assert ctx.upcoming_events[0].name == "FOMC"


def test_market_context_rejects_non_positive_price() -> None:
    with pytest.raises(ValidationError):
        MarketContext(current_price=0.0, vix=15.0)


def test_market_context_rejects_negative_vix() -> None:
    with pytest.raises(ValidationError):
        MarketContext(current_price=100.0, vix=-1.0)


@pytest.mark.parametrize("rsi", [-1.0, 101.0])
def test_market_context_rejects_out_of_band_rsi(rsi: float) -> None:
    with pytest.raises(ValidationError):
        MarketContext(current_price=100.0, vix=15.0, rsi_daily=rsi)


def test_market_context_rejects_negative_realized_vol() -> None:
    with pytest.raises(ValidationError):
        MarketContext(current_price=100.0, vix=15.0, realized_vol_30d=-0.1)
