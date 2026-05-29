"""Unit tests for the Tactical Timing Advisor (SPEC §9 Mode 2).

Covers `src.ai.decision_advisor.generate_timing_plan` plus the pure context
builders (`build_market_context`, `build_timing_portfolio_view`). The Gemini
SDK is never hit — `GeminiClient.generate_with_tool` is mocked to return a
decoded function-call args dict.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from pytest_mock import MockerFixture
from src.ai.client import GeminiClient
from src.ai.decision_advisor import (
    build_market_context,
    build_timing_portfolio_view,
    generate_timing_plan,
)
from src.config import settings
from src.models.portfolio import Portfolio, Position
from src.scoring.base import ActionType, Decision, LayerScore, PillarScore

NOW = datetime(2026, 5, 28, 12, 0, tzinfo=UTC)


def _decision(action: ActionType = ActionType.BUY) -> Decision:
    pillar = PillarScore(pillar="smart_money", score=0.6, weight=0.3, signals=[])
    layer = LayerScore(layer="selection", score=0.6, weight=0.5, pillars=[pillar], computed_at=NOW)
    return Decision(
        ticker="NVDA",
        timestamp=NOW,
        total_score=1.0,
        action=action,
        position_size_pct=7.5,
        layers=[layer],
        reasoning_md="",
        timing_plan=None,
        confidence=0.7,
        risk_overrides=[],
        claude_overrides=[],
    )


def _portfolio() -> Portfolio:
    return Portfolio(
        positions={
            "NVDA": Position(
                ticker="NVDA",
                shares=10.0,
                cost_basis=100.0,
                entry_date=date(2026, 1, 1),
                sector="Technology",
            )
        },
        cash=1000.0,
        last_updated=NOW,
    )


_RAW_SIGNALS = {
    "current_price": 180.0,
    "sma_50_daily": 175.0,
    "sma_200_daily": 150.0,
    "rsi_weekly": 58.0,
    "realized_vol_30d_annualized": 32.0,
    "macro_vix": 18.0,
}

_GEMINI_ARGS = {
    "timing_advice": "scale_in",
    "entries": [
        {"pct_of_target": 50, "trigger": "market_open"},
        {"pct_of_target": 50, "trigger": "price<=175"},
    ],
    "stop_loss_pct": -15,
    "no_go_conditions": ["VIX>25", "gap_up>3%"],
    "narrative": "Entrada escalonada por contexto técnico limpio.",
}


# ===== build_market_context =====


def test_build_market_context_none_without_price() -> None:
    assert build_market_context({"macro_vix": 18.0}) is None
    assert build_market_context({"current_price": 0.0}) is None
    assert build_market_context({"current_price": -5.0}) is None


def test_build_market_context_populates_fields() -> None:
    ctx = build_market_context(_RAW_SIGNALS)
    assert ctx is not None
    assert ctx.current_price == 180.0
    assert ctx.sma_50 == 175.0
    assert ctx.sma_200 == 150.0
    assert ctx.rsi_weekly == 58.0
    assert ctx.realized_vol_30d == 32.0
    assert ctx.vix == 18.0
    assert ctx.upcoming_events == []


def test_build_market_context_defaults_vix_when_missing() -> None:
    ctx = build_market_context({"current_price": 180.0})
    assert ctx is not None
    assert ctx.vix == 0.0


def test_build_market_context_derives_support_resistance_from_smas() -> None:
    # price 180, sma50 175 (below → support), sma200 190 (above → resistance)
    ctx = build_market_context(
        {"current_price": 180.0, "sma_50_daily": 175.0, "sma_200_daily": 190.0}
    )
    assert ctx is not None
    assert ctx.support_levels == [175.0]
    assert ctx.resistance_levels == [190.0]


def test_build_market_context_uptrend_both_smas_are_support() -> None:
    # price above both SMAs (uptrend) → both are support, no resistance
    ctx = build_market_context(
        {"current_price": 220.0, "sma_50_daily": 200.0, "sma_200_daily": 150.0}
    )
    assert ctx is not None
    assert ctx.support_levels == [200.0, 150.0]  # sorted desc (nearest first)
    assert ctx.resistance_levels == []


def test_build_market_context_no_smas_leaves_levels_empty() -> None:
    ctx = build_market_context({"current_price": 180.0})
    assert ctx is not None
    assert ctx.support_levels == []
    assert ctx.resistance_levels == []


# ===== build_timing_portfolio_view =====


def test_build_portfolio_view_computes_percentages() -> None:
    view = build_timing_portfolio_view(_portfolio(), "NVDA", "Technology", {"NVDA": 180.0})
    # position value = 10 * 180 = 1800; total = 1800 + 1000 cash = 2800
    assert view.position_pct == pytest.approx(1800 / 2800 * 100, rel=1e-3)
    assert view.cash_pct == pytest.approx(1000 / 2800 * 100, rel=1e-3)
    assert view.sector_pct == pytest.approx(1800 / 2800 * 100, rel=1e-3)
    assert view.days_since_last_alert is None


def test_build_portfolio_view_no_sector() -> None:
    view = build_timing_portfolio_view(_portfolio(), "NVDA", None, {"NVDA": 180.0})
    assert view.sector_pct == 0.0


# ===== generate_timing_plan =====


@pytest.mark.asyncio
async def test_generate_timing_plan_skips_non_buy_action() -> None:
    plan, overrides = await generate_timing_plan(
        _decision(ActionType.HOLD), _RAW_SIGNALS, _portfolio(), {"NVDA": 180.0}, "Technology"
    )
    assert plan is None
    assert overrides == []


@pytest.mark.asyncio
async def test_generate_timing_plan_skips_without_price() -> None:
    plan, overrides = await generate_timing_plan(
        _decision(ActionType.BUY), {"macro_vix": 18.0}, _portfolio(), {}, "Technology"
    )
    assert plan is None
    assert overrides == []


@pytest.mark.asyncio
async def test_generate_timing_plan_builds_validated_plan(mocker: MockerFixture) -> None:
    fake_client = mocker.MagicMock(spec=GeminiClient)
    fake_client.generate_with_tool = mocker.AsyncMock(return_value=dict(_GEMINI_ARGS))

    plan, overrides = await generate_timing_plan(
        _decision(ActionType.BUY),
        _RAW_SIGNALS,
        _portfolio(),
        {"NVDA": 180.0},
        "Technology",
        client=fake_client,
        watchlist={"NVDA"},
    )

    assert plan is not None
    assert plan.timing_advice == "scale_in"
    assert len(plan.entries) == 2
    assert plan.stop_loss_pct == -15
    assert plan.generated_at is not None
    assert overrides == []  # entries sum to 100, stop loss in range

    fake_client.generate_with_tool.assert_awaited_once()
    kwargs = fake_client.generate_with_tool.await_args.kwargs
    assert kwargs["model"] == settings.gemini_model_reasoning
    assert kwargs["temperature"] == 0.4
    assert "NVDA" in kwargs["prompt"]


@pytest.mark.asyncio
async def test_generate_timing_plan_records_validator_overrides(mocker: MockerFixture) -> None:
    bad_args = dict(_GEMINI_ARGS)
    bad_args["entries"] = [
        {"pct_of_target": 150, "trigger": "market_open"},
        {"pct_of_target": 100, "trigger": "price<=175"},
    ]
    bad_args["stop_loss_pct"] = -40  # beyond -25 → clamp
    fake_client = mocker.MagicMock(spec=GeminiClient)
    fake_client.generate_with_tool = mocker.AsyncMock(return_value=bad_args)

    plan, overrides = await generate_timing_plan(
        _decision(ActionType.STRONG_BUY),
        _RAW_SIGNALS,
        _portfolio(),
        {"NVDA": 180.0},
        "Technology",
        client=fake_client,
    )

    assert plan is not None
    assert plan.stop_loss_pct == -25  # clamped
    assert any("normalizado" in o for o in overrides)
    assert any("clampeado" in o for o in overrides)
