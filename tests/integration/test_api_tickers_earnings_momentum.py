"""Integration tests for `GET /tickers/{ticker}/earnings_momentum`.

Mocks the YFinanceSource dependency so the route is exercised end-to-end
without hitting Yahoo.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import date

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from pytest_mock import MockerFixture
from src.api import dependencies
from src.api.main import app
from src.sources.yfinance_src import (
    EarningsHistory,
    EarningsSurprise,
    EpsTrend,
    QuarterlyRevenue,
)


def _good_data(ticker: str = "MSFT") -> tuple[EpsTrend, EarningsHistory, QuarterlyRevenue]:
    trend = EpsTrend(
        ticker=ticker,
        current_q_estimate=1.65,
        current_q_estimate_90d_ago=1.50,  # +10% → +2
    )
    hist = EarningsHistory(
        ticker=ticker,
        quarters=[
            EarningsSurprise(
                quarter_date=date(2026, 1, 25),
                eps_actual=1.65,
                eps_estimate=1.50,
                surprise_pct=10.0,  # +2
            ),
        ],
    )
    rev = QuarterlyRevenue(
        ticker=ticker,
        quarters=[
            (date(2026, 1, 31), 100.0),
            (date(2025, 10, 31), 95.0),
            (date(2025, 7, 31), 90.0),
            (date(2025, 4, 30), 85.0),
            (date(2025, 1, 31), 80.0),  # YoY +25% → +2
        ],
    )
    return trend, hist, rev


@pytest_asyncio.fixture
async def client(mocker: MockerFixture) -> AsyncIterator[AsyncClient]:
    trend, hist, rev = _good_data()
    stub = mocker.MagicMock()
    stub.fetch_eps_trend = mocker.AsyncMock(return_value=trend)
    stub.fetch_earnings_history = mocker.AsyncMock(return_value=hist)
    stub.fetch_quarterly_revenue = mocker.AsyncMock(return_value=rev)
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: stub

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()


# ===== Happy path =====


@pytest.mark.asyncio
async def test_earnings_momentum_returns_pillarscore_shape(client: AsyncClient) -> None:
    resp = await client.get("/tickers/MSFT/earnings_momentum")
    assert resp.status_code == 200
    body = resp.json()
    assert body["pillar"] == "earnings_momentum"
    assert body["weight"] == 0.30
    # All +2 → pillar +2 (clamped)
    assert body["score"] == pytest.approx(2.0)
    names = {s["name"] for s in body["signals"]}
    assert names == {
        "eps_revisions_pct_90d",
        "earnings_surprise_last_q",
        "sales_growth_yoy",
    }


@pytest.mark.asyncio
async def test_ticker_normalized_to_uppercase(client: AsyncClient) -> None:
    resp = await client.get("/tickers/msft/earnings_momentum")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_etf_returns_skipped_pillar(client: AsyncClient, mocker: MockerFixture) -> None:
    # SPY is in the watchlist + etf_list — should short-circuit.
    resp = await client.get("/tickers/SPY/earnings_momentum")
    assert resp.status_code == 200
    body = resp.json()
    assert body["score"] == 0.0
    assert body["weight"] == 0.0
    assert body["signals"] == []
    assert body["metadata"]["skipped"] is True
    assert "ETF" in body["metadata"]["reason"]


# ===== Missing-data degradations =====


@pytest.mark.asyncio
async def test_missing_eps_trend_yields_neutral_eps_signal(
    client: AsyncClient, mocker: MockerFixture
) -> None:
    """NU-style: yfinance returns empty eps_trend → eps signal score 0 + flag."""
    trend = EpsTrend(ticker="NU", current_q_estimate=None, current_q_estimate_90d_ago=None)
    hist = EarningsHistory(ticker="NU", quarters=[])  # no surprise data either
    rev = QuarterlyRevenue(ticker="NU", quarters=[(date(2026, 1, 31), 100.0)])  # <5 q
    stub = mocker.MagicMock()
    stub.fetch_eps_trend = mocker.AsyncMock(return_value=trend)
    stub.fetch_earnings_history = mocker.AsyncMock(return_value=hist)
    stub.fetch_quarterly_revenue = mocker.AsyncMock(return_value=rev)
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: stub

    resp = await client.get("/tickers/NU/earnings_momentum")
    assert resp.status_code == 200
    body = resp.json()
    assert body["score"] == 0.0
    for s in body["signals"]:
        assert s["score"] == 0.0
        assert s["metadata"].get("missing_data") is True


# ===== Validation =====


@pytest.mark.asyncio
async def test_ticker_not_in_watchlist_returns_404(client: AsyncClient) -> None:
    resp = await client.get("/tickers/GME/earnings_momentum")
    assert resp.status_code == 404


# ===== Error propagation =====


@pytest.mark.asyncio
async def test_source_error_returns_502(client: AsyncClient, mocker: MockerFixture) -> None:
    from src.sources.base import SourceError

    stub = mocker.MagicMock()
    stub.fetch_eps_trend = mocker.AsyncMock(side_effect=SourceError("yfinance down"))
    stub.fetch_earnings_history = mocker.AsyncMock(
        return_value=EarningsHistory(ticker="MSFT", quarters=[])
    )
    stub.fetch_quarterly_revenue = mocker.AsyncMock(
        return_value=QuarterlyRevenue(ticker="MSFT", quarters=[])
    )
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: stub

    resp = await client.get("/tickers/MSFT/earnings_momentum")

    assert resp.status_code == 502
    assert "yfinance" in resp.json()["detail"].lower()
