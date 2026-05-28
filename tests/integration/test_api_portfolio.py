"""Integration tests for the portfolio endpoints (`/portfolio`).

Uses a temp file for `PORTFOLIO_PATH` so the suite doesn't touch `.data/`.
The yfinance source is overridden with a stub that returns canned prices.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from pytest_mock import MockerFixture
from src.api import dependencies
from src.api.main import app
from src.portfolio import store as portfolio_store


@pytest.fixture
def tmp_portfolio_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Redirect the JSON store to a tmp file for the whole test."""
    path = tmp_path / "portfolio.json"
    monkeypatch.setattr(portfolio_store, "PORTFOLIO_PATH", path)
    yield path


def _make_yfin_stub(mocker: MockerFixture):
    stub = mocker.MagicMock()
    stub.fetch_current_price = mocker.AsyncMock(return_value=400.0)
    return stub


@pytest_asyncio.fixture
async def client(mocker: MockerFixture, tmp_portfolio_path: Path) -> AsyncIterator[AsyncClient]:
    yfin = _make_yfin_stub(mocker)
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yfin
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_get_returns_defaults_when_file_missing(client: AsyncClient) -> None:
    resp = await client.get("/portfolio")
    assert resp.status_code == 200
    body = resp.json()
    assert body["cash"] == 100_000.0
    assert body["positions"] == {}
    assert body["total_value"] == 100_000.0
    assert body["cash_pct"] == 100.0


@pytest.mark.asyncio
async def test_put_replaces_state_and_get_returns_it(client: AsyncClient) -> None:
    put_body = {
        "positions": {
            "MSFT": {
                "ticker": "MSFT",
                "shares": 100,
                "cost_basis": 300.0,
                "entry_date": "2026-01-15",
                "sector": "Technology",
            }
        },
        "cash": 20_000.0,
    }
    put_resp = await client.put("/portfolio", json=put_body)
    assert put_resp.status_code == 200
    put_body_response = put_resp.json()
    assert put_body_response["cash"] == 20_000.0
    assert "MSFT" in put_body_response["positions"]

    get_resp = await client.get("/portfolio")
    assert get_resp.status_code == 200
    get_body = get_resp.json()
    assert get_body["cash"] == 20_000.0
    assert get_body["positions"]["MSFT"]["shares"] == 100
    # Total value with mocked price $400: 40k positions + 20k cash = 60k
    assert get_body["total_value"] == 60_000.0
    # MSFT pct: 40k / 60k = 66.67%
    assert get_body["positions_pct"]["MSFT"] == pytest.approx(66.6667, rel=1e-3)


@pytest.mark.asyncio
async def test_post_position_upserts(client: AsyncClient) -> None:
    body = {
        "ticker": "MSFT",
        "shares": 50,
        "cost_basis": 250.0,
        "entry_date": "2026-01-15",
        "sector": "Technology",
    }
    resp = await client.post("/portfolio/positions", json=body)
    assert resp.status_code == 200
    out = resp.json()
    assert "MSFT" in out["positions"]
    assert out["positions"]["MSFT"]["shares"] == 50

    get_resp = await client.get("/portfolio")
    assert get_resp.status_code == 200
    assert "MSFT" in get_resp.json()["positions"]


@pytest.mark.asyncio
async def test_delete_position(client: AsyncClient) -> None:
    # Seed first.
    await client.put(
        "/portfolio",
        json={
            "positions": {
                "MSFT": {
                    "ticker": "MSFT",
                    "shares": 100,
                    "cost_basis": 300.0,
                    "entry_date": "2026-01-15",
                    "sector": "Technology",
                }
            },
            "cash": 20_000.0,
        },
    )
    resp = await client.delete("/portfolio/positions/MSFT")
    assert resp.status_code == 200
    assert "MSFT" not in resp.json()["positions"]


@pytest.mark.asyncio
async def test_delete_unknown_ticker_404(client: AsyncClient) -> None:
    resp = await client.delete("/portfolio/positions/ZZZZ")
    assert resp.status_code == 404
