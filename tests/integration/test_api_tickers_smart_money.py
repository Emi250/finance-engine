"""Integration tests for `GET /tickers/{ticker}/smart_money`.

Mocks the OpenInsider dependency so the route is exercised end-to-end without
hitting the (currently stubbed) source.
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
from src.scoring.layer2_selection import InsiderTransaction


def _buy(name: str, days_ago: int) -> InsiderTransaction:
    """OpenInsider-shaped buy: transaction_type 'P', signed value_usd."""
    trade_date = date.today() - timedelta(days=days_ago)
    return InsiderTransaction(
        ticker="MSFT",
        filing_date=trade_date,
        date=trade_date,
        insider_name=name,
        role="Director",
        transaction_type="P",
        shares=100,
        price=400.0,
        value_usd=40_000.0,
    )


@pytest_asyncio.fixture
async def client(mocker: MockerFixture) -> AsyncIterator[AsyncClient]:
    """ASGI test client with OpenInsider stubbed at the dependency level."""
    stub = mocker.MagicMock()
    stub.fetch_recent_transactions = mocker.AsyncMock(return_value=[])
    app.dependency_overrides[dependencies.get_openinsider_source] = lambda: stub

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()


# ===== Happy path =====


@pytest.mark.asyncio
async def test_smart_money_returns_pillarscore_shape(client: AsyncClient) -> None:
    """Default stub returns no transactions → pillar score = 0."""
    resp = await client.get("/tickers/MSFT/smart_money")

    assert resp.status_code == 200
    body = resp.json()
    assert body["pillar"] == "smart_money"
    assert body["weight"] == 0.30
    assert body["score"] == 0.0
    assert len(body["signals"]) == 4
    names = {s["name"] for s in body["signals"]}
    assert names == {
        "insider_cluster_buying",
        "13f_top_funds_delta",
        "13d_13g_filings",
        "congressional_buys",
    }


@pytest.mark.asyncio
async def test_smart_money_with_three_buyers_scores_plus_two(
    client: AsyncClient, mocker: MockerFixture
) -> None:
    """SPEC §6: 3+ insiders comprando últimos 90d → insider signal +2."""
    transactions = [
        _buy("Satya Nadella", days_ago=10),
        _buy("Amy Hood", days_ago=30),
        _buy("Brad Smith", days_ago=55),
    ]
    stub = mocker.MagicMock()
    stub.fetch_recent_transactions = mocker.AsyncMock(return_value=transactions)
    app.dependency_overrides[dependencies.get_openinsider_source] = lambda: stub

    resp = await client.get("/tickers/MSFT/smart_money")

    assert resp.status_code == 200
    body = resp.json()
    # 2.0 * 0.40 + 0 * 0.60 = 0.80
    assert body["score"] == pytest.approx(0.80)

    insider = next(s for s in body["signals"] if s["name"] == "insider_cluster_buying")
    assert insider["score"] == 2.0
    assert insider["metadata"]["distinct_buyers"] == 3


# ===== Validation =====


@pytest.mark.asyncio
async def test_ticker_normalized_to_uppercase(client: AsyncClient) -> None:
    resp = await client.get("/tickers/msft/smart_money")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_ticker_not_in_watchlist_returns_404(client: AsyncClient) -> None:
    resp = await client.get("/tickers/GME/smart_money")
    assert resp.status_code == 404
    assert "watchlist" in resp.json()["detail"]


# ===== Error propagation =====


@pytest.mark.asyncio
async def test_source_error_returns_502(client: AsyncClient, mocker: MockerFixture) -> None:
    from src.sources.base import SourceError

    stub = mocker.MagicMock()
    stub.fetch_recent_transactions = mocker.AsyncMock(side_effect=SourceError("openinsider down"))
    app.dependency_overrides[dependencies.get_openinsider_source] = lambda: stub

    resp = await client.get("/tickers/MSFT/smart_money")

    assert resp.status_code == 502
    assert "insider source failed" in resp.json()["detail"]
