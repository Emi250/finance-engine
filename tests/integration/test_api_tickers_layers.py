"""Integration tests for `/tickers/{ticker}/layer2` and `/tickers/{ticker}/layer3`.

Mocks both YFinance and OpenInsider source dependencies so the routes run
end-to-end without network calls.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import date, timedelta

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from pytest_mock import MockerFixture
from src.api import dependencies
from src.api.main import app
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

# ===== Fixtures =====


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


def _make_yfin_stub(mocker: MockerFixture, *, daily: PriceHistory, weekly: PriceHistory):
    stub = mocker.MagicMock()
    stub.fetch_history = mocker.AsyncMock(
        side_effect=lambda ticker, period, interval, **kw: daily if interval == "1d" else weekly
    )
    stub.fetch_company_info = mocker.AsyncMock(
        return_value=CompanyInfo(ticker="X", market_cap=3_000_000_000_000)
    )
    stub.fetch_eps_trend = mocker.AsyncMock(
        return_value=EpsTrend(ticker="X", current_q_estimate=1.65, current_q_estimate_90d_ago=1.50)
    )
    stub.fetch_earnings_history = mocker.AsyncMock(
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
    stub.fetch_quarterly_revenue = mocker.AsyncMock(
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
    stub.fetch_short_interest = mocker.AsyncMock(return_value=ShortInterest(ticker="X"))
    stub.fetch_valuation_info = mocker.AsyncMock(return_value=ValuationInfo(ticker="X"))
    stub.fetch_nearest_put_call_ratio = mocker.AsyncMock(return_value=None)
    return stub


@pytest_asyncio.fixture
async def client_healthy(mocker: MockerFixture) -> AsyncIterator[AsyncClient]:
    """Healthy ticker: passes filters, full pillar suite."""
    yfin = _make_yfin_stub(mocker, daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    insider = mocker.MagicMock()
    insider.fetch_recent_transactions = mocker.AsyncMock(return_value=[])

    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yfin
    app.dependency_overrides[dependencies.get_openinsider_source] = lambda: insider

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


# ===== Layer 2 =====


@pytest.mark.asyncio
async def test_layer2_healthy_ticker_returns_full_5_pillar_score(
    client_healthy: AsyncClient,
) -> None:
    resp = await client_healthy.get("/tickers/MSFT/layer2")
    assert resp.status_code == 200
    body = resp.json()
    assert body["layer"] == "selection"
    assert body["weight"] == 0.50
    assert len(body["pillars"]) == 5
    names = {p["pillar"] for p in body["pillars"]}
    assert names == {
        "smart_money",
        "earnings_momentum",
        "analyst_filtered",
        "sentiment_contrarian",
        "valuation",
    }
    # smart_money + earnings + sentiment + valuation are active; only
    # analyst_filtered remains stubbed.
    assert body["metadata"]["pillars_active"] == 4
    assert body["metadata"]["pillars_stubbed"] == 1


@pytest.mark.asyncio
async def test_layer2_spy_returns_etf_bypass_metadata(
    mocker: MockerFixture,
) -> None:
    """SPY → no fetching, etf_bypass metadata."""
    yfin = _make_yfin_stub(mocker, daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    insider = mocker.MagicMock()
    insider.fetch_recent_transactions = mocker.AsyncMock(return_value=[])
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yfin
    app.dependency_overrides[dependencies.get_openinsider_source] = lambda: insider

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get("/tickers/SPY/layer2")
    app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["score"] == 0.0
    assert body["weight"] == 0.50
    assert body["pillars"] == []
    assert body["metadata"]["etf_bypass"] is True
    assert "ETF" in body["metadata"]["reason"]


@pytest.mark.asyncio
async def test_layer2_eliminated_returns_minus_three_with_reasons(
    mocker: MockerFixture,
) -> None:
    """Dollar volume below the $5M floor → filter fires → -3 sentinel + reasons.

    1M shares × $2 = $2M dollar volume → below the $5M floor under the
    dollar-volume rule.
    """
    yfin = _make_yfin_stub(
        mocker,
        daily=_daily(2.0, 1_000_000),
        weekly=_weekly(2.0),
    )
    insider = mocker.MagicMock()
    insider.fetch_recent_transactions = mocker.AsyncMock(return_value=[])
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yfin
    app.dependency_overrides[dependencies.get_openinsider_source] = lambda: insider

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get("/tickers/MSFT/layer2")
    app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["score"] == -3.0
    assert body["pillars"] == []
    assert body["metadata"]["eliminated"] is True
    assert isinstance(body["metadata"]["reasons"], list)
    assert len(body["metadata"]["reasons"]) >= 1


@pytest.mark.asyncio
async def test_layer2_ticker_not_in_watchlist_returns_404(
    client_healthy: AsyncClient,
) -> None:
    resp = await client_healthy.get("/tickers/GME/layer2")
    assert resp.status_code == 404


# ===== Layer 3 =====


@pytest.mark.asyncio
async def test_layer3_healthy_ticker_returns_timing_pillar(
    client_healthy: AsyncClient,
) -> None:
    resp = await client_healthy.get("/tickers/MSFT/layer3")
    assert resp.status_code == 200
    body = resp.json()
    assert body["layer"] == "timing"
    assert body["weight"] == 0.20
    assert len(body["pillars"]) == 1
    timing = body["pillars"][0]
    assert timing["pillar"] == "timing"
    assert len(timing["signals"]) == 5
    sig_names = {s["name"] for s in timing["signals"]}
    assert sig_names == {
        "support_resistance_distance",
        "volume_profile",
        "options_skew",
        "rsi_weekly",
        "realized_vol_regime",
    }
    # 3 active, 2 stubbed.
    assert body["metadata"]["signals_active"] == 3
    assert body["metadata"]["signals_stubbed"] == 2


@pytest.mark.asyncio
async def test_layer3_etf_is_NOT_bypassed(mocker: MockerFixture) -> None:
    """Layer 3 (pure technicals) applies to SPY too."""
    yfin = _make_yfin_stub(mocker, daily=_daily(100.0, 10_000_000), weekly=_weekly(100.0))
    insider = mocker.MagicMock()
    insider.fetch_recent_transactions = mocker.AsyncMock(return_value=[])
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yfin
    app.dependency_overrides[dependencies.get_openinsider_source] = lambda: insider

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get("/tickers/SPY/layer3")
    app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    # Has full timing pillar, no etf_bypass flag.
    assert "etf_bypass" not in body["metadata"]
    assert len(body["pillars"][0]["signals"]) == 5


@pytest.mark.asyncio
async def test_layer3_empty_history_degrades_gracefully(
    mocker: MockerFixture,
) -> None:
    """yfinance returning empty DataFrame → signals score 0 with missing_data flag."""
    empty = PriceHistory(ticker="X", interval="1d", points=[])
    yfin = mocker.MagicMock()
    yfin.fetch_history = mocker.AsyncMock(return_value=empty)
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yfin

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get("/tickers/MSFT/layer3")
    app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    # All real signals show missing_data; stubs still show stub.
    for sig in body["pillars"][0]["signals"]:
        if sig["name"] in {"volume_profile", "options_skew"}:
            assert sig["metadata"].get("status") == "stub"
        else:
            assert sig["metadata"].get("missing_data") is True
    assert body["score"] == 0.0
