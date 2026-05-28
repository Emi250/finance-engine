"""Unit tests for `src.scoring.risk` — portfolio-aware Risk Management overlay (SPEC §11).

Covers all 5 portfolio rules plus the preserved confidence-degradation rule:

- Rule 0: low_confidence_degradation (preserved from MVP)
- Rule 1: stop_loss_triggered
- Rule 2: eliminated_with_position
- Rule 3: max_position_pct
- Rule 4: max_sector_pct
- Rule 5: min_cash_pct
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from src.models.portfolio import Portfolio, Position
from src.scoring.base import (
    ActionType,
    Decision,
    LayerScore,
    PillarScore,
    RiskLimits,
)
from src.scoring.risk import LOW_CONFIDENCE_THRESHOLD, apply_risk_overlay

NOW = datetime(2026, 5, 25, tzinfo=UTC)


# ===== Builders =====


def _make_decision(
    *,
    ticker: str = "MSFT",
    action: ActionType = ActionType.BUY,
    position_size_pct: float = 7.5,
    confidence: float = 0.9,
    total_score: float = 1.0,
    metadata: dict | None = None,
) -> Decision:
    layers = [
        LayerScore(
            layer="macro",
            score=0.0,
            weight=0.30,
            pillars=[PillarScore(pillar="macro", score=0.0, weight=1.0, signals=[])],
            computed_at=NOW,
        ),
        LayerScore(
            layer="selection",
            score=0.0,
            weight=0.50,
            pillars=[PillarScore(pillar="smart_money", score=0.0, weight=0.30, signals=[])],
            computed_at=NOW,
        ),
        LayerScore(
            layer="timing",
            score=0.0,
            weight=0.20,
            pillars=[PillarScore(pillar="timing", score=0.0, weight=1.0, signals=[])],
            computed_at=NOW,
        ),
    ]
    return Decision(
        ticker=ticker,
        timestamp=NOW,
        total_score=total_score,
        action=action,
        position_size_pct=position_size_pct,
        layers=layers,
        reasoning_md="",
        timing_plan=None,
        confidence=confidence,
        risk_overrides=[],
        claude_overrides=[],
        metadata=metadata or {},
    )


def _portfolio_with(
    msft_pct_target: float | None = None,
    *,
    msft_cost_basis: float = 300.0,
    total_target: float = 140_000.0,
    extra_positions: dict[str, Position] | None = None,
) -> tuple[Portfolio, dict[str, float]]:
    """Build a portfolio + prices dict where MSFT occupies a specific % of total value.

    Total portfolio value is pinned at `total_target` (default $140k). The MSFT
    share count is sized so MSFT lands at exactly `msft_pct_target`% of that
    total when priced at $400/share, and cash is set to whatever's left after
    MSFT + any `extra_positions` (also priced at $400/share).
    """
    positions: dict[str, Position] = {}
    main_value = 0.0
    if msft_pct_target is not None:
        main_value = total_target * (msft_pct_target / 100.0)
        shares = main_value / 400.0
        if shares > 0:
            positions["MSFT"] = Position(
                ticker="MSFT",
                shares=shares,
                cost_basis=msft_cost_basis,
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
    extras_value = 0.0
    if extra_positions:
        positions.update(extra_positions)
        extras_value = sum(p.shares * 400.0 for p in extra_positions.values())
    cash = max(0.0, total_target - main_value - extras_value)
    portfolio = Portfolio(positions=positions, cash=cash, last_updated=NOW)
    prices = {"MSFT": 400.0, **dict.fromkeys(extra_positions or {}, 400.0)}
    return portfolio, prices


# ===== Rule 0: confidence degradation =====


@pytest.mark.asyncio
async def test_strong_buy_degraded_on_low_confidence() -> None:
    decision = _make_decision(
        action=ActionType.STRONG_BUY, position_size_pct=10.0, confidence=0.3, total_score=1.6
    )
    portfolio = Portfolio(positions={}, cash=100_000.0, last_updated=NOW)
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=400.0,
        ticker="MSFT",
        sector="Technology",
        prices={"MSFT": 400.0},
    )
    assert result.action == ActionType.BUY
    assert result.position_size_pct == 7.5
    assert any(ov.rule == "low_confidence_degradation" for ov in overrides)


# ===== Passthrough cases =====


@pytest.mark.asyncio
async def test_empty_portfolio_buy_passthrough() -> None:
    """Empty portfolio + BUY → no portfolio overrides."""
    decision = _make_decision(action=ActionType.BUY, position_size_pct=7.5)
    portfolio = Portfolio(positions={}, cash=100_000.0, last_updated=NOW)
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=400.0,
        ticker="MSFT",
        sector="Technology",
        prices={"MSFT": 400.0},
    )
    assert result.action == ActionType.BUY
    assert result.position_size_pct == 7.5
    assert overrides == []


@pytest.mark.asyncio
async def test_sell_action_passthrough() -> None:
    """SELL bypasses all BUY-only rules."""
    decision = _make_decision(action=ActionType.SELL, position_size_pct=-75.0)
    portfolio, prices = _portfolio_with(msft_pct_target=8.0)
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=400.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
    )
    assert result.action == ActionType.SELL
    assert overrides == []


@pytest.mark.asyncio
async def test_hold_action_passthrough() -> None:
    decision = _make_decision(action=ActionType.HOLD, position_size_pct=0.0)
    portfolio = Portfolio(positions={}, cash=100_000.0, last_updated=NOW)
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=400.0,
        ticker="MSFT",
        sector="Technology",
        prices={"MSFT": 400.0},
    )
    assert result.action == ActionType.HOLD
    assert overrides == []


# ===== Rule 3: max_position_pct =====


@pytest.mark.asyncio
async def test_position_8pct_plus_buy_3pct_reduced_to_2pct() -> None:
    """Position at 8% + BUY +3% would hit 11% → reduced to +2% (cap=10%)."""
    decision = _make_decision(action=ActionType.BUY, position_size_pct=3.0)
    portfolio, prices = _portfolio_with(msft_pct_target=8.0)
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=400.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
    )
    assert result.action == ActionType.BUY
    assert result.position_size_pct == pytest.approx(2.0, rel=1e-3)
    assert any(ov.rule == "max_position_pct" for ov in overrides)


@pytest.mark.asyncio
async def test_position_at_cap_degraded_to_hold() -> None:
    """Position already at 10% → STRONG_BUY degraded to HOLD with size=0."""
    decision = _make_decision(
        action=ActionType.STRONG_BUY, position_size_pct=10.0, confidence=0.9, total_score=1.6
    )
    portfolio, prices = _portfolio_with(msft_pct_target=10.0)
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=400.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
    )
    assert result.action == ActionType.HOLD
    assert result.position_size_pct == 0.0
    assert any(ov.rule == "max_position_pct" for ov in overrides)


# ===== Rule 4: max_sector_pct =====


@pytest.mark.asyncio
async def test_sector_28pct_plus_buy_3pct_degraded_to_hold() -> None:
    """Sector at 28% + proposed 3% in same sector → HOLD."""
    decision = _make_decision(ticker="GOOGL", action=ActionType.BUY, position_size_pct=3.0)
    # MSFT 14% + NVDA 14% = 28% Tech total
    extra = {
        "NVDA": Position(
            ticker="NVDA",
            shares=49.0,  # 49 * 400 = 19,600 → ~14%
            cost_basis=600.0,
            entry_date=date(2026, 2, 1),
            sector="Technology",
        )
    }
    portfolio, prices = _portfolio_with(msft_pct_target=14.0, extra_positions=extra)
    prices["GOOGL"] = 150.0
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=150.0,
        ticker="GOOGL",
        sector="Technology",
        prices=prices,
    )
    assert result.action == ActionType.HOLD
    assert any(ov.rule == "max_sector_pct" for ov in overrides)


@pytest.mark.asyncio
async def test_sector_none_skips_check_with_warning(caplog) -> None:
    decision = _make_decision(ticker="ZZZZ", action=ActionType.BUY, position_size_pct=3.0)
    portfolio = Portfolio(positions={}, cash=100_000.0, last_updated=NOW)
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=100.0,
        ticker="ZZZZ",
        sector=None,
        prices={"ZZZZ": 100.0},
    )
    assert result.action == ActionType.BUY
    # No sector rule firing.
    assert not any(ov.rule == "max_sector_pct" for ov in overrides)


# ===== Rule 1: stop_loss =====


@pytest.mark.asyncio
async def test_stop_loss_triggers_at_minus_15pct_exact() -> None:
    """cost_basis=100, current=85 → drawdown = -15.0% → triggers (boundary inclusive)."""
    decision = _make_decision(action=ActionType.BUY, position_size_pct=3.0)
    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=100.0,
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=10_000.0,
        last_updated=NOW,
    )
    prices = {"MSFT": 85.0}
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=85.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
    )
    assert result.action == ActionType.SELL
    assert any(ov.rule == "stop_loss_triggered" for ov in overrides)


@pytest.mark.asyncio
async def test_stop_loss_below_threshold_triggers() -> None:
    """cost_basis=100, current=84 → drawdown = -16% → triggers."""
    decision = _make_decision(
        action=ActionType.STRONG_BUY, position_size_pct=10.0, confidence=0.9, total_score=1.6
    )
    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=100.0,
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=10_000.0,
        last_updated=NOW,
    )
    prices = {"MSFT": 84.0}
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=84.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
    )
    assert result.action == ActionType.SELL
    assert any(ov.rule == "stop_loss_triggered" for ov in overrides)


@pytest.mark.asyncio
async def test_stop_loss_just_above_threshold_does_not_trigger() -> None:
    """cost_basis=100, current=86 → drawdown = -14% → no stop loss.

    Position is intentionally kept tiny (< 1% of portfolio) so the test only
    exercises the stop-loss rule — neither max_position nor min_cash should
    fire and obscure the result.
    """
    decision = _make_decision(action=ActionType.BUY, position_size_pct=3.0)
    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=10,
                cost_basis=100.0,
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=90_000.0,
        last_updated=NOW,
    )
    prices = {"MSFT": 86.0}
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=86.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
    )
    assert result.action == ActionType.BUY
    assert not any(ov.rule == "stop_loss_triggered" for ov in overrides)


@pytest.mark.asyncio
async def test_stop_loss_overrides_max_position() -> None:
    """Position at 12% + drawdown ≥ 15% → SELL wins over max_position HOLD."""
    decision = _make_decision(
        action=ActionType.STRONG_BUY,
        position_size_pct=10.0,
        confidence=0.9,
        total_score=1.6,
    )
    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=100.0,  # cost basis below current → drawdown
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=1_000.0,
        last_updated=NOW,
    )
    prices = {"MSFT": 84.0}
    # Position value = 100 * 84 = 8400; total = 8400 + 1000 = 9400; ~89% position
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=84.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
    )
    assert result.action == ActionType.SELL
    rules = {ov.rule for ov in overrides}
    assert "stop_loss_triggered" in rules


# ===== Rule 5: min_cash =====


@pytest.mark.asyncio
async def test_buy_reduced_to_preserve_cash_floor() -> None:
    """BUY that would push cash below 10% → size reduced to hit floor."""
    decision = _make_decision(action=ActionType.BUY, position_size_pct=10.0)
    # Portfolio: 100 MSFT @ $400 = $40k positions, $5k cash → total $45k
    # 10% buy = $4.5k; cash after = $500 = 1.1% → below 10% floor.
    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=400.0,
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=5_000.0,
        last_updated=NOW,
    )
    prices = {"MSFT": 400.0, "GOOGL": 150.0}
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=150.0,
        ticker="GOOGL",
        sector="Communication Services",
        prices=prices,
    )
    # Max buy = cash - total*0.10 = 5000 - 4500 = 500 → 500/45000 = 1.11%
    assert result.position_size_pct == pytest.approx(500 / 45000 * 100, rel=1e-3)
    assert any(ov.rule == "min_cash_pct" for ov in overrides)


@pytest.mark.asyncio
async def test_buy_no_room_degrades_to_hold() -> None:
    """BUY with no room left → HOLD."""
    decision = _make_decision(action=ActionType.BUY, position_size_pct=7.5)
    # cash exactly at floor → nothing can be deployed
    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=400.0,
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=4_000.0,  # total = 44k, floor = 4.4k, cash=4k → max_buy negative
        last_updated=NOW,
    )
    prices = {"MSFT": 400.0, "GOOGL": 150.0}
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=150.0,
        ticker="GOOGL",
        sector="Communication Services",
        prices=prices,
    )
    assert result.action == ActionType.HOLD
    assert any(ov.rule == "min_cash_pct" for ov in overrides)


@pytest.mark.asyncio
async def test_buy_with_zero_cash_degrades_to_hold() -> None:
    decision = _make_decision(action=ActionType.BUY, position_size_pct=7.5)
    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=400.0,
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=0.0,
        last_updated=NOW,
    )
    prices = {"MSFT": 400.0, "GOOGL": 150.0}
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=150.0,
        ticker="GOOGL",
        sector="Communication Services",
        prices=prices,
    )
    assert result.action == ActionType.HOLD
    assert any(ov.rule == "min_cash_pct" for ov in overrides)


# ===== Rule 2: eliminated_with_position =====


@pytest.mark.asyncio
async def test_eliminated_with_position_keeps_sell() -> None:
    """Eliminated + position exists → SELL preserved."""
    decision = _make_decision(
        action=ActionType.SELL,
        position_size_pct=-100.0,
        total_score=-2.0,
        confidence=1.0,
        metadata={"eliminated_by_filters": True, "elimination_reasons": ["mass_insider_selling"]},
    )
    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=400.0,
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=10_000.0,
        last_updated=NOW,
    )
    prices = {"MSFT": 410.0}
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=410.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
    )
    assert result.action == ActionType.SELL
    # No `eliminated_with_position` override fired (has position).
    assert not any(ov.rule == "eliminated_with_position" for ov in overrides)


@pytest.mark.asyncio
async def test_eliminated_without_position_degrades_to_hold() -> None:
    decision = _make_decision(
        ticker="ZZZZ",
        action=ActionType.SELL,
        position_size_pct=-100.0,
        total_score=-2.0,
        confidence=1.0,
        metadata={"eliminated_by_filters": True, "elimination_reasons": ["mass_insider_selling"]},
    )
    portfolio = Portfolio(positions={}, cash=100_000.0, last_updated=NOW)
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=50.0,
        ticker="ZZZZ",
        sector="Technology",
        prices={"ZZZZ": 50.0},
    )
    assert result.action == ActionType.HOLD
    assert result.position_size_pct == 0.0
    assert any(ov.rule == "eliminated_with_position" for ov in overrides)


# ===== Chaining =====


@pytest.mark.asyncio
async def test_multiple_overrides_chain() -> None:
    """Low confidence STRONG_BUY + already at max position → degradation + max_position."""
    decision = _make_decision(
        action=ActionType.STRONG_BUY,
        position_size_pct=10.0,
        confidence=0.3,  # low → degrade to BUY first
        total_score=1.6,
    )
    portfolio, prices = _portfolio_with(msft_pct_target=10.0)  # already at cap
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=400.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
    )
    rules = {ov.rule for ov in overrides}
    assert "low_confidence_degradation" in rules
    assert "max_position_pct" in rules
    assert result.action == ActionType.HOLD


# ===== Price fallback =====


@pytest.mark.asyncio
async def test_price_fallback_to_cost_basis_when_missing(caplog) -> None:
    """When a held ticker's price isn't in `prices`, fall back to cost_basis."""
    decision = _make_decision(
        ticker="GOOGL",
        action=ActionType.BUY,
        position_size_pct=3.0,
    )
    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=300.0,  # 100 * 300 = 30k via fallback
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=20_000.0,
        last_updated=NOW,
    )
    # MSFT price missing from prices → fallback should compute against 30k.
    prices = {"GOOGL": 150.0}
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=150.0,
        ticker="GOOGL",
        sector="Communication Services",
        prices=prices,
    )
    # Total value = 30k + 20k = 50k, BUY 3% = 1500, cash post = 18500 = 37% → OK
    assert result.action == ActionType.BUY
    # The rule that fires: none (passthrough), since cash floor 10% is OK.
    assert not any(ov.rule == "min_cash_pct" for ov in overrides)


# ===== Custom limits =====


@pytest.mark.asyncio
async def test_custom_limits_override_defaults() -> None:
    """Caller can pass tighter `RiskLimits`."""
    decision = _make_decision(action=ActionType.BUY, position_size_pct=7.5)
    portfolio, prices = _portfolio_with(msft_pct_target=4.0)  # 4% existing
    tight = RiskLimits(MAX_POSITION_PCT=5.0)
    result, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=400.0,
        ticker="MSFT",
        sector="Technology",
        prices=prices,
        limits=tight,
    )
    # 4 + 7.5 > 5 → reduced to (5 - 4) = 1%.
    assert result.position_size_pct == pytest.approx(1.0, rel=1e-3)
    assert any(ov.rule == "max_position_pct" for ov in overrides)


@pytest.mark.asyncio
async def test_low_confidence_threshold_constant() -> None:
    """Sanity: the constant matches the SPEC threshold."""
    assert LOW_CONFIDENCE_THRESHOLD == 0.5
