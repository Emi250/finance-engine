"""Unit tests for `compute_layer2` (layer 2 aggregator).

Mocks yfinance + OpenInsider at the source-object level so the aggregator
exercises its full filter → pillar fan-out path without touching the
network.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from src.scoring.base import LayerScore
from src.scoring.layer2_selection import (
    ANALYST_FILTERED_PILLAR_WEIGHT,
    LAYER2_ELIMINATED_SENTINEL,
    LAYER2_WEIGHT_IN_TOTAL,
    SENTIMENT_CONTRARIAN_PILLAR_WEIGHT,
    VALUATION_PILLAR_WEIGHT,
    compute_analyst_filtered,
    compute_layer2,
    compute_sentiment_contrarian,
    compute_valuation,
)
from src.sources.yfinance_src import (
    CompanyInfo,
    EarningsHistory,
    EarningsSurprise,
    EpsTrend,
    PriceHistory,
    PricePoint,
    QuarterlyRevenue,
)

NOW = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)


# ===== Helpers =====


def _daily(close: float, volume: int, n: int = 60) -> PriceHistory:
    """Daily history: `n` bars at constant close/volume."""
    points = [
        PricePoint(
            date=date(2026, 1, 1) + timedelta(days=i),
            open=close,
            high=close,
            low=close,
            close=close,
            volume=volume,
        )
        for i in range(n)
    ]
    return PriceHistory(ticker="X", interval="1d", points=points)


def _weekly(close: float, n: int = 260) -> PriceHistory:
    """Weekly history at constant close — enough for SMA200."""
    points = [
        PricePoint(
            date=date(2021, 1, 1) + timedelta(weeks=i),
            open=close,
            high=close,
            low=close,
            close=close,
            volume=10_000_000,
        )
        for i in range(n)
    ]
    return PriceHistory(ticker="X", interval="1wk", points=points)


def _good_eps_trend() -> EpsTrend:
    return EpsTrend(
        ticker="X", current_q_estimate=1.65, current_q_estimate_90d_ago=1.50
    )


def _good_earnings() -> EarningsHistory:
    return EarningsHistory(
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


def _good_revenue() -> QuarterlyRevenue:
    return QuarterlyRevenue(
        ticker="X",
        quarters=[
            (date(2026, 1, 31), 100.0),
            (date(2025, 10, 31), 95.0),
            (date(2025, 7, 31), 90.0),
            (date(2025, 4, 30), 85.0),
            (date(2025, 1, 31), 80.0),
        ],
    )


def _make_yfin_stub(
    *,
    daily: PriceHistory,
    weekly: PriceHistory,
    info_mc: int | None = 3_000_000_000_000,
    eps_trend: EpsTrend | None = None,
    earnings: EarningsHistory | None = None,
    revenue: QuarterlyRevenue | None = None,
) -> MagicMock:
    stub = MagicMock()
    stub.fetch_history = AsyncMock(
        side_effect=lambda ticker, period, interval, **kw: daily
        if interval == "1d"
        else weekly
    )
    stub.fetch_company_info = AsyncMock(
        return_value=CompanyInfo(ticker="X", market_cap=info_mc)
    )
    stub.fetch_eps_trend = AsyncMock(return_value=eps_trend or _good_eps_trend())
    stub.fetch_earnings_history = AsyncMock(return_value=earnings or _good_earnings())
    stub.fetch_quarterly_revenue = AsyncMock(return_value=revenue or _good_revenue())
    return stub


def _make_openinsider_stub(transactions: list = None) -> MagicMock:
    stub = MagicMock()
    stub.fetch_recent_transactions = AsyncMock(return_value=transactions or [])
    return stub


# ===== Stub pillar invariants =====


def test_stub_analyst_filtered_marked() -> None:
    p = compute_analyst_filtered("MSFT")
    assert p.pillar == "analyst_filtered"
    assert p.score == 0.0
    assert p.weight == ANALYST_FILTERED_PILLAR_WEIGHT == 0.15
    assert p.metadata["status"] == "stub"


def test_stub_sentiment_contrarian_marked() -> None:
    p = compute_sentiment_contrarian("MSFT")
    assert p.pillar == "sentiment_contrarian"
    assert p.weight == SENTIMENT_CONTRARIAN_PILLAR_WEIGHT == 0.15
    assert p.metadata["status"] == "stub"


def test_stub_valuation_marked() -> None:
    p = compute_valuation("MSFT")
    assert p.pillar == "valuation"
    assert p.weight == VALUATION_PILLAR_WEIGHT == 0.10
    assert p.metadata["status"] == "stub"


def test_stub_weights_plus_active_weights_sum_to_one() -> None:
    """Smart_money (0.30) + earnings (0.30) + stubs (0.15+0.15+0.10) = 1.0.

    This is the invariant the aggregator relies on for weighted sums.
    """
    total = (
        0.30  # smart_money
        + 0.30  # earnings_momentum
        + ANALYST_FILTERED_PILLAR_WEIGHT
        + SENTIMENT_CONTRARIAN_PILLAR_WEIGHT
        + VALUATION_PILLAR_WEIGHT
    )
    assert total == pytest.approx(1.0)


# ===== ETF bypass =====


@pytest.mark.asyncio
async def test_etf_bypass_returns_zero_score_metadata() -> None:
    """SPY → no fetching, score 0, weight 0.50, etf_bypass flag."""
    yfin = _make_yfin_stub(daily=_daily(100, 10_000_000), weekly=_weekly(100))
    insider = _make_openinsider_stub()

    layer = await compute_layer2("SPY", yfin=yfin, openinsider=insider, as_of=NOW)

    assert isinstance(layer, LayerScore)
    assert layer.layer == "selection"
    assert layer.weight == LAYER2_WEIGHT_IN_TOTAL == 0.50
    assert layer.score == 0.0
    assert layer.pillars == []
    assert layer.metadata["etf_bypass"] is True
    assert "ETF" in layer.metadata["reason"]
    # No fetches issued.
    yfin.fetch_history.assert_not_called()
    insider.fetch_recent_transactions.assert_not_called()


@pytest.mark.asyncio
async def test_etf_bypass_case_insensitive() -> None:
    yfin = _make_yfin_stub(daily=_daily(100, 10_000_000), weekly=_weekly(100))
    insider = _make_openinsider_stub()
    layer = await compute_layer2("spy", yfin=yfin, openinsider=insider, as_of=NOW)
    assert layer.metadata["etf_bypass"] is True


# ===== Elimination via filters =====


@pytest.mark.asyncio
async def test_low_volume_eliminates_with_sentinel() -> None:
    """volume 1M < 5M floor → eliminated → score -3."""
    yfin = _make_yfin_stub(
        daily=_daily(100, 1_000_000), weekly=_weekly(100, n=260)
    )
    insider = _make_openinsider_stub()
    layer = await compute_layer2("MSFT", yfin=yfin, openinsider=insider, as_of=NOW)
    assert layer.score == LAYER2_ELIMINATED_SENTINEL == -3.0
    assert layer.metadata["eliminated"] is True
    assert layer.pillars == []
    assert any("volume_30d_avg" in r for r in layer.metadata["reasons"])


@pytest.mark.asyncio
async def test_weekly_downtrend_eliminates_with_sentinel() -> None:
    """Price below both SMAs (downtrend) → eliminated."""
    # Daily close at low, weekly history at HIGH, so SMAs are well above price.
    yfin = _make_yfin_stub(
        daily=_daily(50.0, 10_000_000), weekly=_weekly(200.0, n=260)
    )
    insider = _make_openinsider_stub()
    layer = await compute_layer2("MSFT", yfin=yfin, openinsider=insider, as_of=NOW)
    assert layer.score == LAYER2_ELIMINATED_SENTINEL
    assert any("downtrend" in r.lower() or "sma" in r.lower() for r in layer.metadata["reasons"])


@pytest.mark.asyncio
async def test_eps_estimate_dropping_eliminates() -> None:
    """Filter 3: mean EPS estimate dropped >5% in 90d → -3 sentinel."""
    bad_trend = EpsTrend(
        ticker="MSFT", current_q_estimate=0.85, current_q_estimate_90d_ago=1.00
    )
    yfin = _make_yfin_stub(
        daily=_daily(100.0, 10_000_000),
        weekly=_weekly(100.0),
        eps_trend=bad_trend,
    )
    insider = _make_openinsider_stub()
    layer = await compute_layer2("MSFT", yfin=yfin, openinsider=insider, as_of=NOW)
    assert layer.score == LAYER2_ELIMINATED_SENTINEL
    assert any("EPS estimate dropped" in r for r in layer.metadata["reasons"])


@pytest.mark.asyncio
async def test_eliminated_ticker_does_not_compute_pillars() -> None:
    """Eliminated tickers must not pay for the pillar-stage fetches.

    `eps_trend` IS fetched before filters now (filter #3 needs it), so
    only the remaining earnings inputs must stay unfetched.
    """
    yfin = _make_yfin_stub(daily=_daily(100, 1_000_000), weekly=_weekly(100))
    insider = _make_openinsider_stub()
    await compute_layer2("MSFT", yfin=yfin, openinsider=insider, as_of=NOW)
    # eps_trend IS fetched (filter input).
    yfin.fetch_eps_trend.assert_called_once()
    # But the remaining pillar inputs are skipped for eliminated tickers.
    yfin.fetch_earnings_history.assert_not_called()
    yfin.fetch_quarterly_revenue.assert_not_called()


# ===== Healthy ticker — full path =====


@pytest.mark.asyncio
async def test_healthy_ticker_computes_5_pillars() -> None:
    """Volume + SMAs OK + market cap large → filters pass → 5 pillars."""
    yfin = _make_yfin_stub(daily=_daily(100, 10_000_000), weekly=_weekly(100))
    insider = _make_openinsider_stub()

    layer = await compute_layer2("MSFT", yfin=yfin, openinsider=insider, as_of=NOW)

    assert layer.score > 0  # earnings_momentum is +2 → ~0.6 contribution
    assert len(layer.pillars) == 5
    pillar_names = {p.pillar for p in layer.pillars}
    assert pillar_names == {
        "smart_money",
        "earnings_momentum",
        "analyst_filtered",
        "sentiment_contrarian",
        "valuation",
    }
    # 2 active, 3 stubbed
    assert layer.metadata["pillars_active"] == 2
    assert layer.metadata["pillars_stubbed"] == 3


@pytest.mark.asyncio
async def test_pillar_weights_not_renormalized() -> None:
    """SPEC §6 weights are emitted as-is. Sum is 1.0 because all pillars present,
    but the aggregator must not divide by surviving weights.
    """
    yfin = _make_yfin_stub(daily=_daily(100, 10_000_000), weekly=_weekly(100))
    insider = _make_openinsider_stub()
    layer = await compute_layer2("MSFT", yfin=yfin, openinsider=insider, as_of=NOW)
    weights = {p.pillar: p.weight for p in layer.pillars}
    assert weights == {
        "smart_money": 0.30,
        "earnings_momentum": 0.30,
        "analyst_filtered": 0.15,
        "sentiment_contrarian": 0.15,
        "valuation": 0.10,
    }


@pytest.mark.asyncio
async def test_healthy_score_equals_weighted_sum_of_pillars() -> None:
    """No renormalization → layer score == sum(p.score * p.weight)."""
    yfin = _make_yfin_stub(daily=_daily(100, 10_000_000), weekly=_weekly(100))
    insider = _make_openinsider_stub()
    layer = await compute_layer2("MSFT", yfin=yfin, openinsider=insider, as_of=NOW)
    expected = sum(p.score * p.weight for p in layer.pillars)
    expected = max(-2.0, min(2.0, expected))
    assert layer.score == pytest.approx(expected)
