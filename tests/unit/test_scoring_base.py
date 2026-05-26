"""Validation tests for the Pydantic models in src/scoring/base.py."""

from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError
from src.scoring.base import (
    BUY_FAMILY,
    SELL_FAMILY,
    ActionType,
    Decision,
    EntryStep,
    LayerScore,
    PillarScore,
    Signal,
    TimingPlan,
)

NOW = datetime(2026, 5, 25, 12, 0, 0)


def _signal(score: float = 0.5) -> Signal:
    return Signal(
        name="yield_curve_2s10s",
        value=42.0,
        score=score,
        weight=0.20,
        source="fred:T10Y2Y",
        timestamp=NOW,
    )


def _pillar(score: float = 0.6) -> PillarScore:
    return PillarScore(pillar="smart_money", score=score, weight=0.30, signals=[_signal()])


def _layer(score: float = 0.4) -> LayerScore:
    return LayerScore(
        layer="macro",
        score=score,
        weight=0.30,
        pillars=[_pillar()],
        regime="risk_on",
        computed_at=NOW,
    )


# ===== ActionType enum =====


def test_action_type_has_all_seven_spec_actions() -> None:
    assert {a.value for a in ActionType} == {
        "STRONG_BUY",
        "BUY",
        "ACCUMULATE",
        "HOLD",
        "TRIM",
        "SELL",
        "STRONG_SELL",
    }


def test_buy_and_sell_families_are_disjoint_and_exclude_hold() -> None:
    assert BUY_FAMILY.isdisjoint(SELL_FAMILY)
    assert ActionType.HOLD not in BUY_FAMILY
    assert ActionType.HOLD not in SELL_FAMILY


# ===== Signal =====


def test_signal_accepts_score_at_boundaries() -> None:
    _signal(score=-2.0)
    _signal(score=2.0)


@pytest.mark.parametrize("bad_score", [-2.01, 2.01, 5.0, -10.0])
def test_signal_rejects_score_outside_range(bad_score: float) -> None:
    with pytest.raises(ValidationError, match="score"):
        _signal(score=bad_score)


def test_signal_metadata_defaults_independently() -> None:
    """Pydantic v2: ensure default_factory gives each instance its own dict."""
    s1 = _signal()
    s2 = _signal()
    s1.metadata["k"] = "v"
    assert s2.metadata == {}


# ===== PillarScore / LayerScore =====


def test_pillar_score_rejects_out_of_range() -> None:
    with pytest.raises(ValidationError):
        PillarScore(pillar="x", score=3.0, weight=0.1, signals=[])


@pytest.mark.parametrize("layer_name", ["macro", "selection", "timing"])
def test_layer_score_accepts_three_layer_literals(layer_name: str) -> None:
    LayerScore(
        layer=layer_name,  # type: ignore[arg-type]
        score=0.0,
        weight=0.3,
        pillars=[],
        computed_at=NOW,
    )


def test_layer_score_rejects_unknown_layer() -> None:
    with pytest.raises(ValidationError):
        LayerScore(
            layer="quantum",  # type: ignore[arg-type]
            score=0.0,
            weight=0.3,
            pillars=[],
            computed_at=NOW,
        )


# ===== EntryStep / TimingPlan =====


def test_entry_step_default_conditions_is_independent_list() -> None:
    a = EntryStep(pct_of_target=50.0, trigger="market_open")
    b = EntryStep(pct_of_target=50.0, trigger="market_open")
    a.conditions.append("VIX<25")
    assert b.conditions == []


def test_timing_plan_accepts_spec_advice_literals() -> None:
    for advice in (
        "act_now",
        "wait_dip",
        "wait_breakout",
        "wait_event",
        "scale_in",
        "defer_review",
    ):
        TimingPlan(
            timing_advice=advice,  # type: ignore[arg-type]
            entries=[],
            stop_loss_price=None,
            stop_loss_pct=None,
            narrative="test",
            generated_at=NOW,
        )


def test_timing_plan_rejects_unknown_advice() -> None:
    with pytest.raises(ValidationError):
        TimingPlan(
            timing_advice="hodl_forever",  # type: ignore[arg-type]
            entries=[],
            stop_loss_price=None,
            stop_loss_pct=None,
            narrative="x",
            generated_at=NOW,
        )


# ===== Decision =====


def _minimal_decision(action: ActionType = ActionType.BUY) -> Decision:
    return Decision(
        ticker="MSFT",
        timestamp=NOW,
        total_score=0.9,
        action=action,
        position_size_pct=7.5,
        layers=[_layer()],
        reasoning_md="Strong convergence.",
        timing_plan=None,
        confidence=0.75,
    )


def test_decision_minimal_construction() -> None:
    d = _minimal_decision()
    assert d.action == ActionType.BUY
    assert d.risk_overrides == []
    assert d.claude_overrides == []


def test_decision_rejects_total_score_above_two() -> None:
    with pytest.raises(ValidationError, match="total_score"):
        Decision(
            ticker="MSFT",
            timestamp=NOW,
            total_score=2.1,
            action=ActionType.STRONG_BUY,
            position_size_pct=10.0,
            layers=[_layer()],
            reasoning_md="x",
            timing_plan=None,
            confidence=0.9,
        )


@pytest.mark.parametrize("bad_conf", [-0.01, 1.01, 2.0])
def test_decision_rejects_confidence_outside_unit_interval(bad_conf: float) -> None:
    with pytest.raises(ValidationError, match="confidence"):
        Decision(
            ticker="MSFT",
            timestamp=NOW,
            total_score=0.5,
            action=ActionType.HOLD,
            position_size_pct=0.0,
            layers=[_layer()],
            reasoning_md="x",
            timing_plan=None,
            confidence=bad_conf,
        )


def test_decision_can_carry_timing_plan_for_buy_actions() -> None:
    plan = TimingPlan(
        timing_advice="scale_in",
        entries=[
            EntryStep(pct_of_target=50.0, trigger="market_open"),
            EntryStep(pct_of_target=50.0, trigger="price<=180", conditions=["VIX<25"]),
        ],
        stop_loss_price=170.0,
        stop_loss_pct=-12.0,
        no_go_conditions=["gap_up>3%"],
        upcoming_events=["earnings 2026-08-27"],
        narrative="Phased entry on macro tailwind.",
        generated_at=NOW,
    )
    d = Decision(
        ticker="NVDA",
        timestamp=NOW,
        total_score=1.24,
        action=ActionType.BUY,
        position_size_pct=7.5,
        layers=[_layer()],
        reasoning_md="Convergence on macro + earnings momentum.",
        timing_plan=plan,
        confidence=0.82,
    )
    assert d.timing_plan is not None
    assert sum(e.pct_of_target for e in d.timing_plan.entries) == 100.0
