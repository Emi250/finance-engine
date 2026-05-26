"""Unit tests for `src.ai.validators.validate_timing_plan` (SPEC §9)."""

from __future__ import annotations

from datetime import datetime

import pytest
from src.ai.validators import validate_timing_plan
from src.scoring.base import (
    ActionType,
    Decision,
    EntryStep,
    LayerScore,
    PillarScore,
    Signal,
    TimingPlan,
)

WATCHLIST: set[str] = {"MSFT", "NVDA", "TSM", "SPY"}


# ===== Fixtures =====


def _make_decision(action: ActionType, ticker: str = "NVDA") -> Decision:
    """Minimal Decision with one filled layer, valid against Pydantic constraints."""
    now = datetime(2026, 5, 25, 12, 0, 0)
    sig = Signal(
        name="dummy",
        value=0.0,
        score=1.0,
        weight=1.0,
        source="test",
        timestamp=now,
    )
    layer = LayerScore(
        layer="macro",
        score=1.0,
        weight=0.3,
        pillars=[PillarScore(pillar="dummy", score=1.0, weight=1.0, signals=[sig])],
        regime="risk_on",
        computed_at=now,
    )
    return Decision(
        ticker=ticker,
        timestamp=now,
        total_score=1.0,
        action=action,
        position_size_pct=5.0,
        layers=[layer],
        reasoning_md="",
        timing_plan=None,
        confidence=0.7,
    )


def _make_plan(
    *,
    advice: str = "act_now",
    entries: list[tuple[float, str]] | None = None,
    stop_loss_pct: float | None = -15.0,
) -> TimingPlan:
    if entries is None:
        entries = [(60.0, "market_open"), (40.0, "price<=180")]
    return TimingPlan(
        timing_advice=advice,  # type: ignore[arg-type]
        entries=[EntryStep(pct_of_target=p, trigger=t) for p, t in entries],
        stop_loss_price=180.0,
        stop_loss_pct=stop_loss_pct,
        no_go_conditions=["VIX>25", "gap_up>3%"],
        upcoming_events=[],
        narrative="test",
        generated_at=datetime(2026, 5, 25),
    )


# ===== Constraint 1: negative action forces defer_review =====


@pytest.mark.parametrize(
    "action",
    [ActionType.HOLD, ActionType.TRIM, ActionType.SELL, ActionType.STRONG_SELL],
)
def test_negative_action_forces_defer_review_and_clears_entries(
    action: ActionType,
) -> None:
    plan = _make_plan(advice="act_now")
    decision = _make_decision(action)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    assert validated.timing_advice == "defer_review"
    assert validated.entries == []
    assert any("defer_review" in o for o in overrides)
    assert any(action.value in o for o in overrides)


def test_negative_action_already_defer_review_emits_no_override() -> None:
    plan = _make_plan(advice="defer_review", entries=[])
    decision = _make_decision(ActionType.HOLD)

    _, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    assert overrides == []


@pytest.mark.parametrize(
    "action",
    [ActionType.STRONG_BUY, ActionType.BUY, ActionType.ACCUMULATE],
)
def test_buy_family_keeps_timing_advice_intact(action: ActionType) -> None:
    plan = _make_plan(advice="act_now")
    decision = _make_decision(action)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    assert validated.timing_advice == "act_now"
    assert len(validated.entries) == 2
    assert not any("defer_review" in o for o in overrides)


# ===== Constraint 2: entries sum normalized =====


def test_entries_sum_below_range_is_normalized_to_100() -> None:
    # 30 + 20 = 50, below 75
    plan = _make_plan(entries=[(30.0, "market_open"), (20.0, "price<=180")])
    decision = _make_decision(ActionType.BUY)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    new_sum = sum(e.pct_of_target for e in validated.entries)
    assert new_sum == pytest.approx(100.0)
    # ratio preserved
    assert validated.entries[0].pct_of_target == pytest.approx(60.0)
    assert validated.entries[1].pct_of_target == pytest.approx(40.0)
    assert any("50.0%" in o and "100%" in o for o in overrides)


def test_entries_sum_above_range_is_normalized_to_100() -> None:
    # 100 + 80 = 180, above 125
    plan = _make_plan(entries=[(100.0, "open"), (80.0, "dip")])
    decision = _make_decision(ActionType.BUY)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    new_sum = sum(e.pct_of_target for e in validated.entries)
    assert new_sum == pytest.approx(100.0)
    assert validated.entries[0].pct_of_target == pytest.approx(100 * 100 / 180)
    assert any("180" in o and "fuera de rango" in o for o in overrides)


@pytest.mark.parametrize("total", [75.0, 100.0, 125.0])
def test_entries_sum_inside_range_is_left_alone(total: float) -> None:
    plan = _make_plan(entries=[(total / 2, "a"), (total / 2, "b")])
    decision = _make_decision(ActionType.BUY)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    assert sum(e.pct_of_target for e in validated.entries) == pytest.approx(total)
    assert not any("normalizado" in o for o in overrides)


# ===== Constraint 3: stop loss clamping =====


def test_stop_loss_below_minus_25_is_clamped_to_minus_25() -> None:
    plan = _make_plan(stop_loss_pct=-40.0)
    decision = _make_decision(ActionType.BUY)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    assert validated.stop_loss_pct == -25.0
    assert any("-40" in o and "clampeado" in o for o in overrides)


def test_stop_loss_above_minus_8_is_clamped_to_minus_8() -> None:
    plan = _make_plan(stop_loss_pct=-5.0)
    decision = _make_decision(ActionType.BUY)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    assert validated.stop_loss_pct == -8.0
    assert any("-5" in o and "clampeado" in o for o in overrides)


@pytest.mark.parametrize("sl", [-8.0, -15.0, -25.0])
def test_stop_loss_inside_bounds_is_left_alone(sl: float) -> None:
    plan = _make_plan(stop_loss_pct=sl)
    decision = _make_decision(ActionType.BUY)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    assert validated.stop_loss_pct == sl
    assert not any("clampeado" in o for o in overrides)


def test_stop_loss_none_is_left_none() -> None:
    plan = _make_plan(stop_loss_pct=None)
    decision = _make_decision(ActionType.BUY)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    assert validated.stop_loss_pct is None
    assert not any("clampeado" in o for o in overrides)


# ===== No-violation path =====


def test_valid_plan_returns_empty_overrides() -> None:
    plan = _make_plan(advice="act_now", stop_loss_pct=-15.0)
    decision = _make_decision(ActionType.BUY)

    validated, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    assert overrides == []
    assert validated.timing_advice == "act_now"
    assert validated.stop_loss_pct == -15.0


def test_multiple_violations_emit_multiple_overrides() -> None:
    # Negative action + bad entries sum + bad stop loss
    plan = _make_plan(
        advice="act_now",
        entries=[(200.0, "x")],
        stop_loss_pct=-50.0,
    )
    decision = _make_decision(ActionType.HOLD)

    _, overrides = validate_timing_plan(plan, decision, WATCHLIST)

    # HOLD path clears entries before sum-check, so entries override won't fire.
    # But defer_review + stop-loss clamp must both be present.
    assert any("defer_review" in o for o in overrides)
    assert any("clampeado" in o for o in overrides)
