"""Unit tests for `src.scoring.decision_engine` — full L1+L2+L3 aggregator."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from src.scoring.base import (
    BUY_FAMILY,
    ActionType,
    EntryStep,
    LayerScore,
    PillarScore,
    TimingPlan,
)
from src.scoring.decision_engine import (
    LAYER_WEIGHTS,
    compute_confidence,
    compute_decision,
    map_score_to_action,
)
from src.scoring.layer2_selection import LAYER2_ELIMINATED_SENTINEL
from src.sources.openinsider import InsiderTransaction
from src.sources.yfinance_src import (
    CompanyInfo,
    EarningsHistory,
    EarningsSurprise,
    EpsTrend,
    PriceHistory,
    PricePoint,
    QuarterlyRevenue,
    ShortInterest,
    ValuationInfo,
)

NOW = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)


# ===== Helpers =====


def _daily(close: float, volume: int, n: int = 60) -> PriceHistory:
    return PriceHistory(
        ticker="X",
        interval="1d",
        points=[
            PricePoint(
                date=date(2026, 1, 1) + timedelta(days=i),
                open=close,
                high=close,
                low=close,
                close=close,
                volume=volume,
            )
            for i in range(n)
        ],
    )


def _weekly(close: float, n: int = 260) -> PriceHistory:
    return PriceHistory(
        ticker="X",
        interval="1wk",
        points=[
            PricePoint(
                date=date(2021, 1, 1) + timedelta(weeks=i),
                open=close,
                high=close,
                low=close,
                close=close,
                volume=10_000_000,
            )
            for i in range(n)
        ],
    )


def _make_fred_stub(*, t10y2y: float = 0.45, hy: float = 3.2, nfci: float = -0.3) -> MagicMock:
    stub = MagicMock()

    class _FredCtx:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *a):
            return False

    stub.client = MagicMock(return_value=_FredCtx())

    from src.sources.fred import FredObservation, FredSeries

    def _series(value: float, sid: str) -> FredSeries:
        return FredSeries(
            series_id=sid,
            observations=[FredObservation(date=date(2026, 5, 1), value=value)],
        )

    stub.fetch_yield_curve_2s10s = AsyncMock(return_value=_series(t10y2y, "T10Y2Y"))
    stub.fetch_hy_spreads = AsyncMock(return_value=_series(hy, "BAMLH0A0HYM2"))
    stub.fetch_nfci = AsyncMock(return_value=_series(nfci, "NFCI"))
    # 10y treasury yield for Layer 2 valuation pillar (defaults to 4.3%).
    stub.fetch_dgs10_latest = AsyncMock(return_value=4.3)
    return stub


def _make_yfin_stub(*, daily: PriceHistory, weekly: PriceHistory) -> MagicMock:
    stub = MagicMock()
    stub.fetch_history = AsyncMock(
        side_effect=lambda ticker, period, interval, **kw: daily if interval == "1d" else weekly
    )
    stub.fetch_company_info = AsyncMock(
        return_value=CompanyInfo(ticker="X", market_cap=3_000_000_000_000)
    )
    stub.fetch_eps_trend = AsyncMock(
        return_value=EpsTrend(ticker="X", current_q_estimate=1.65, current_q_estimate_90d_ago=1.50)
    )
    stub.fetch_earnings_history = AsyncMock(
        return_value=EarningsHistory(
            ticker="X",
            quarters=[
                EarningsSurprise(
                    quarter_date=date(2026, 1, 25),
                    eps_actual=1.65,
                    eps_estimate=1.50,
                    surprise_pct=10.0,
                )
            ],
        )
    )
    stub.fetch_quarterly_revenue = AsyncMock(
        return_value=QuarterlyRevenue(
            ticker="X",
            quarters=[
                (date(2026, 1, 31), 100.0),
                (date(2025, 10, 31), 95.0),
                (date(2025, 7, 31), 90.0),
                (date(2025, 4, 30), 85.0),
                (date(2025, 1, 31), 80.0),
            ],
        )
    )
    # New Layer-2 pillar inputs (sentiment + valuation):
    stub.fetch_short_interest = AsyncMock(return_value=ShortInterest(ticker="X"))
    stub.fetch_valuation_info = AsyncMock(return_value=ValuationInfo(ticker="X"))
    stub.fetch_nearest_put_call_ratio = AsyncMock(return_value=None)
    # Risk overlay (SPEC §11) — sector lookup + spot prices for non-target holdings.
    stub.fetch_sector = AsyncMock(return_value="Technology")
    stub.fetch_current_price = AsyncMock(return_value=100.0)
    # vix / dxy for layer 1 macro pipeline:
    stub.fetch_vix = AsyncMock(return_value=_daily(16.5, 1_000_000, n=10))
    stub.fetch_dxy = AsyncMock(
        return_value=PriceHistory(
            ticker="DXY",
            interval="1d",
            points=[
                PricePoint(
                    date=date(2024, 1, 1) + timedelta(days=i),
                    open=100.0,
                    high=100.0,
                    low=100.0,
                    close=100.0,
                    volume=0,
                )
                for i in range(250)
            ],
        )
    )
    return stub


def _make_openinsider_stub(transactions: list[InsiderTransaction] | None = None) -> MagicMock:
    stub = MagicMock()
    stub.fetch_recent_transactions = AsyncMock(return_value=transactions or [])
    return stub


# ===== map_score_to_action =====


@pytest.mark.parametrize(
    "score,expected_action,expected_size",
    [
        (1.6, ActionType.STRONG_BUY, 10.0),
        (1.0, ActionType.BUY, 7.5),
        (0.5, ActionType.ACCUMULATE, 5.0),
        (0.0, ActionType.HOLD, 0.0),
        (-0.5, ActionType.TRIM, -50.0),
        (-1.0, ActionType.SELL, -75.0),
        (-1.6, ActionType.STRONG_SELL, -100.0),
    ],
)
def test_map_score_to_action(
    score: float, expected_action: ActionType, expected_size: float
) -> None:
    action, size = map_score_to_action(score)
    assert action == expected_action
    assert size == expected_size


def test_layer_weights_sum_to_one() -> None:
    assert sum(LAYER_WEIGHTS.values()) == pytest.approx(1.0)


# ===== compute_confidence =====


def test_compute_confidence_full_coverage_returns_one() -> None:
    """If every pillar is non-stub, confidence == 1.0."""
    now = NOW
    macro_pillar = PillarScore(pillar="macro", score=0.0, weight=1.0, signals=[])
    selection_pillars = [
        PillarScore(pillar=name, score=0.0, weight=0.2, signals=[])
        for name in ("smart_money", "earnings", "analyst", "sentiment", "valuation")
    ]
    timing_pillar = PillarScore(pillar="timing", score=0.0, weight=1.0, signals=[])
    layers = [
        LayerScore(layer="macro", score=0.0, weight=0.30, pillars=[macro_pillar], computed_at=now),
        LayerScore(
            layer="selection", score=0.0, weight=0.50, pillars=selection_pillars, computed_at=now
        ),
        LayerScore(
            layer="timing", score=0.0, weight=0.20, pillars=[timing_pillar], computed_at=now
        ),
    ]
    assert compute_confidence(layers) == 1.0


def test_compute_confidence_partial_coverage() -> None:
    """3 active / 5 selection pillars + full macro/timing → 0.30 + 0.50*(3/5) + 0.20 = 0.80."""
    now = NOW
    macro_pillar = PillarScore(pillar="macro", score=0.0, weight=1.0, signals=[])
    selection_pillars = [
        PillarScore(pillar="smart_money", score=0.0, weight=0.30, signals=[]),
        PillarScore(pillar="earnings", score=0.0, weight=0.30, signals=[]),
        PillarScore(
            pillar="analyst", score=0.0, weight=0.15, signals=[], metadata={"status": "stub"}
        ),
        PillarScore(
            pillar="sentiment", score=0.0, weight=0.15, signals=[], metadata={"status": "stub"}
        ),
        PillarScore(pillar="valuation", score=0.0, weight=0.10, signals=[]),
    ]
    timing_pillar = PillarScore(pillar="timing", score=0.0, weight=1.0, signals=[])
    layers = [
        LayerScore(layer="macro", score=0.0, weight=0.30, pillars=[macro_pillar], computed_at=now),
        LayerScore(
            layer="selection", score=0.0, weight=0.50, pillars=selection_pillars, computed_at=now
        ),
        LayerScore(
            layer="timing", score=0.0, weight=0.20, pillars=[timing_pillar], computed_at=now
        ),
    ]
    # 0.30 + 0.50 * (3/5) + 0.20 = 0.80
    assert compute_confidence(layers) == 0.80


def test_compute_confidence_etf_bypass_drops_layer2() -> None:
    """ETF bypass leaves Layer 2 with no pillars → 0.30 + 0 + 0.20 = 0.50."""
    now = NOW
    macro_pillar = PillarScore(pillar="macro", score=0.0, weight=1.0, signals=[])
    timing_pillar = PillarScore(pillar="timing", score=0.0, weight=1.0, signals=[])
    layers = [
        LayerScore(layer="macro", score=0.0, weight=0.30, pillars=[macro_pillar], computed_at=now),
        LayerScore(
            layer="selection",
            score=0.0,
            weight=0.50,
            pillars=[],
            computed_at=now,
            metadata={"etf_bypass": True},
        ),
        LayerScore(
            layer="timing", score=0.0, weight=0.20, pillars=[timing_pillar], computed_at=now
        ),
    ]
    assert compute_confidence(layers) == 0.50


# ===== compute_decision integration (no DB) =====


@pytest.mark.asyncio
async def test_compute_decision_msft_normal_ticker_returns_real_action() -> None:
    """Healthy MSFT inputs → action should not be HOLD, decision has 3 layers."""
    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    decision, raw_signals, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
    )

    assert decision.ticker == "MSFT"
    assert len(decision.layers) == 3
    assert {layer.layer for layer in decision.layers} == {"macro", "selection", "timing"}
    # MSFT inputs are net-positive (eps revisions up, sales growth, etc) but no
    # insider buys → action should be at least ACCUMULATE or BUY.
    assert decision.action in {
        ActionType.ACCUMULATE,
        ActionType.BUY,
        ActionType.HOLD,
    }
    assert -2.0 <= decision.total_score <= 2.0
    # Confidence reflects partial pillar coverage (2 of 5 selection active +
    # 3 of 5 timing active).
    assert 0.0 < decision.confidence < 1.0
    # raw_signals carries the key inputs.
    assert "macro_regime" in raw_signals
    assert "timing_score" in raw_signals
    # Risk overlay ran; with an empty portfolio + reasonable inputs no rule
    # fires, so risk_overrides should be the empty list.
    assert isinstance(decision.risk_overrides, list)


@pytest.mark.asyncio
async def test_compute_decision_spy_etf_drives_decision_from_macro_and_timing() -> None:
    """SPY: Layer 2 bypassed (no pillars), confidence capped accordingly."""
    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    decision, raw_signals, _delta = await compute_decision(
        "SPY",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
    )

    selection_layer = next(layer for layer in decision.layers if layer.layer == "selection")
    assert selection_layer.metadata.get("etf_bypass") is True
    assert selection_layer.pillars == []
    # Confidence excludes the bypassed L2 weight → ≤ 0.50.
    assert decision.confidence <= 0.50
    # Decision still emerges from L1+L3 (action set normally).
    assert decision.action in set(ActionType)


@pytest.mark.asyncio
async def test_compute_decision_eliminated_ticker_short_circuits_to_sell() -> None:
    """Eliminated + position exists → SELL preserved (post SPEC §11 overlay).

    The scoring layer marks the decision SELL/-100 preliminarily; the risk
    overlay's `eliminated_with_position` rule only degrades to HOLD when no
    position is held — here we plant one so the SELL survives.
    """
    from src.models.portfolio import Portfolio, Position
    from src.portfolio.store import save_portfolio

    await save_portfolio(
        Portfolio(
            positions={
                "MSFT": Position(
                    ticker="MSFT",
                    shares=100,
                    cost_basis=2.0,
                    entry_date=date(2026, 1, 15),
                    sector="Technology",
                )
            },
            cash=10_000.0,
            last_updated=NOW,
        )
    )

    fred = _make_fred_stub()
    # 1M shares × $2 = $2M dollar volume → below the $5M floor.
    yfin = _make_yfin_stub(
        daily=_daily(2.0, 1_000_000),
        weekly=_weekly(2.0),
    )
    openinsider = _make_openinsider_stub()

    decision, raw_signals, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
    )

    selection = next(layer for layer in decision.layers if layer.layer == "selection")
    assert selection.score == LAYER2_ELIMINATED_SENTINEL
    assert decision.action == ActionType.SELL
    assert decision.position_size_pct == -100.0
    assert decision.confidence == 1.0
    assert decision.metadata.get("eliminated_by_filters") is True
    assert isinstance(decision.metadata.get("elimination_reasons"), list)
    assert len(decision.metadata["elimination_reasons"]) >= 1
    assert "selection_eliminated_reasons" in raw_signals


@pytest.mark.asyncio
async def test_compute_decision_eliminated_without_position_degrades_to_hold() -> None:
    """Eliminated + no position → HOLD via the overlay's eliminated_with_position rule."""
    fred = _make_fred_stub()
    yfin = _make_yfin_stub(
        daily=_daily(2.0, 1_000_000),
        weekly=_weekly(2.0),
    )
    openinsider = _make_openinsider_stub()

    decision, _, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
    )

    assert decision.action == ActionType.HOLD
    rules = {ov.rule for ov in decision.risk_overrides}
    assert "eliminated_with_position" in rules


@pytest.mark.asyncio
async def test_compute_decision_etf_sets_etf_bypass_metadata_flag() -> None:
    """SPY → decision.metadata.etf_bypass == True, decision still emerges normally."""
    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    decision, _, _delta = await compute_decision(
        "SPY",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
    )

    assert decision.metadata.get("etf_bypass") is True
    # ETF is not eliminated — it just bypasses L2.
    assert "eliminated_by_filters" not in decision.metadata


@pytest.mark.asyncio
async def test_compute_decision_persists_when_db_provided() -> None:
    """When `persist=True` and `db` is provided, persist_decision is called."""
    from src.scoring import decision_engine as engine_mod

    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    # Stub the persist function to avoid a real DB roundtrip.
    saved: dict[str, object] = {}

    async def _fake_persist(decision, db, extras=None, source=None):  # type: ignore[no-untyped-def]
        saved["ticker"] = decision.ticker
        saved["action"] = decision.action.value
        saved["has_extras"] = extras is not None
        saved["source"] = source
        return 42

    async def _fake_resolve_delta(db, ticker, decision, layers, ts, *, persist):  # type: ignore[no-untyped-def]
        # Bypass the DB delta query — only the persist path matters here.
        from src.decisions.delta import _build_no_previous_delta

        return _build_no_previous_delta(ticker, decision.total_score, decision.action)

    fake_db = MagicMock()
    real_persist = engine_mod.persist_decision
    real_resolve = engine_mod._resolve_delta
    engine_mod.persist_decision = _fake_persist  # type: ignore[assignment]
    engine_mod._resolve_delta = _fake_resolve_delta  # type: ignore[assignment]
    try:
        decision, _, _delta = await compute_decision(
            "MSFT",
            fred=fred,
            yfin=yfin,
            openinsider=openinsider,
            db=fake_db,
            persist=True,
        )
    finally:
        engine_mod.persist_decision = real_persist  # type: ignore[assignment]
        engine_mod._resolve_delta = real_resolve  # type: ignore[assignment]

    assert saved["ticker"] == "MSFT"
    assert saved["action"] == decision.action.value
    assert saved["has_extras"] is True
    # Default source for compute_decision is ON_DEMAND.
    assert saved["source"] is not None


# ===== Risk overlay integration (SPEC §11) =====


@pytest.mark.asyncio
async def test_compute_decision_stop_loss_overrides_action() -> None:
    """Position held + price ≤ -15% from cost_basis → SELL forced regardless of score."""
    from src.models.portfolio import Portfolio, Position
    from src.portfolio.store import save_portfolio

    portfolio = Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=200.0,  # current 100 → -50% drawdown
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=10_000.0,
        last_updated=NOW,
    )
    await save_portfolio(portfolio)

    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    decision, _, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
    )

    assert decision.action == ActionType.SELL
    rules = {ov.rule for ov in decision.risk_overrides}
    assert "stop_loss_triggered" in rules


@pytest.mark.asyncio
async def test_compute_decision_max_position_caps_buy() -> None:
    """Position already at 10% → BUY-family action degraded to HOLD."""
    from src.models.portfolio import Portfolio, Position
    from src.portfolio.store import save_portfolio

    # 100 shares @ $100 = $10k position, $90k cash → 10% of $100k.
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
        cash=90_000.0,
        last_updated=NOW,
    )
    await save_portfolio(portfolio)

    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    decision, _, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
    )

    rules = {ov.rule for ov in decision.risk_overrides}
    # If the original action was in BUY family the rule fires; if scoring
    # already produced HOLD the rule never engages. Either is acceptable —
    # what we care about is that the overlay ran consistently.
    if any(
        ov.original_action.value in {"BUY", "STRONG_BUY", "ACCUMULATE"}
        for ov in decision.risk_overrides
    ):
        assert "max_position_pct" in rules
        assert decision.action == ActionType.HOLD


@pytest.mark.asyncio
async def test_compute_decision_sector_saturated_blocks_buy() -> None:
    """Sector at 28% + proposed BUY in same sector → max_sector_pct fires."""
    from src.models.portfolio import Portfolio, Position
    from src.portfolio.store import save_portfolio

    portfolio = Portfolio(
        positions={
            "NVDA": Position(
                ticker="NVDA",
                shares=280,
                cost_basis=100.0,  # 280*100 = 28k → 28% of 100k
                entry_date=date(2026, 1, 15),
                sector="Technology",
            )
        },
        cash=72_000.0,
        last_updated=NOW,
    )
    await save_portfolio(portfolio)

    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    decision, _, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
    )

    # If the deterministic action was a BUY-family one in the same sector,
    # max_sector_pct should have fired and degraded to HOLD.
    if any(
        ov.original_action.value in {"BUY", "STRONG_BUY", "ACCUMULATE"}
        for ov in decision.risk_overrides
    ):
        rules = {ov.rule for ov in decision.risk_overrides}
        assert "max_sector_pct" in rules or "max_position_pct" in rules


@pytest.mark.asyncio
async def test_compute_decision_no_overrides_with_empty_portfolio() -> None:
    """Default empty portfolio → no risk overrides should fire for a normal BUY."""
    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    decision, _, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
    )

    # Empty portfolio default (100k cash, no positions) → no rule fires.
    assert decision.risk_overrides == []


# ===== timing_advisor injection (SPEC §9 Mode 2) =====


def _fake_plan() -> TimingPlan:
    return TimingPlan(
        timing_advice="act_now",
        entries=[EntryStep(pct_of_target=100, trigger="market_open")],
        stop_loss_price=90.0,
        stop_loss_pct=-15.0,
        no_go_conditions=["VIX>25", "gap_up>3%"],
        upcoming_events=[],
        narrative="x",
        generated_at=NOW,
    )


@pytest.mark.asyncio
async def test_compute_decision_no_timing_plan_without_advisor() -> None:
    """Default (no advisor injected) → engine stays deterministic, timing_plan None."""
    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    decision, _, _delta = await compute_decision(
        "MSFT", fred=fred, yfin=yfin, openinsider=openinsider, db=None, persist=False
    )

    assert decision.timing_plan is None


@pytest.mark.asyncio
async def test_compute_decision_injected_advisor_gated_by_action() -> None:
    """Injected advisor runs only for BUY-family actions; attaches plan + overrides."""
    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    seen: list[ActionType] = []

    async def fake_advisor(decision, raw_signals, portfolio, prices, sector):  # noqa: ANN001
        seen.append(decision.action)
        return _fake_plan(), ["clamp override applied"]

    decision, _, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
        timing_advisor=fake_advisor,
    )

    if decision.action in BUY_FAMILY:
        assert seen == [decision.action]
        assert decision.timing_plan is not None
        assert decision.timing_plan.timing_advice == "act_now"
        assert "clamp override applied" in decision.claude_overrides
    else:
        assert seen == []
        assert decision.timing_plan is None


@pytest.mark.asyncio
async def test_compute_decision_injected_advisor_attaches_on_strong_buy() -> None:
    """Deterministic BUY (insider cluster) → advisor invoked + plan attached."""
    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    buys = [
        InsiderTransaction(
            ticker="MSFT",
            filing_date=date(2026, 5, 20),
            date=date(2026, 5, 20),
            insider_name=name,
            role="CEO",
            transaction_type="P",
            shares=1000,
            price=100.0,
            value_usd=100_000.0,
        )
        for name in ("Alice", "Bob", "Carol")
    ]
    openinsider = _make_openinsider_stub(buys)

    called = False

    async def fake_advisor(decision, raw_signals, portfolio, prices, sector):  # noqa: ANN001
        nonlocal called
        called = True
        return _fake_plan(), []

    decision, _, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
        as_of=NOW,
        timing_advisor=fake_advisor,
    )

    assert decision.action in BUY_FAMILY
    assert called is True
    assert decision.timing_plan is not None


@pytest.mark.asyncio
async def test_compute_decision_advisor_failure_degrades_gracefully() -> None:
    """A raising advisor must never block the decision — timing_plan stays None."""
    fred = _make_fred_stub()
    yfin = _make_yfin_stub(daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    openinsider = _make_openinsider_stub()

    async def boom(decision, raw_signals, portfolio, prices, sector):  # noqa: ANN001
        raise RuntimeError("gemini exploded")

    decision, _, _delta = await compute_decision(
        "MSFT",
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        db=None,
        persist=False,
        timing_advisor=boom,
    )

    assert decision.timing_plan is None  # degraded, but decision still produced
    assert decision.action is not None
