"""Integration tests for `GET /macro/current` with and without ?synthesis=true.

The whole upstream stack (FRED, yfinance, Gemini) is mocked — the test asserts
the wiring of the route, not the behavior of the data sources or the model.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from pytest_mock import MockerFixture
from src.api import dependencies
from src.api.main import app
from src.api.routes import macro as macro_routes
from src.scoring.base import LayerScore, PillarScore, Signal


def _fake_layer1() -> LayerScore:
    now = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)
    return LayerScore(
        layer="macro",
        score=0.85,
        weight=0.3,
        regime="risk_on",
        computed_at=now,
        pillars=[
            PillarScore(
                pillar="macro_credit",
                score=1.5,
                weight=1.0,
                signals=[
                    Signal(
                        name="yield_curve_2s10s",
                        value=45.0,
                        score=1.0,
                        weight=0.2,
                        source="fred:T10Y2Y",
                        timestamp=now,
                    ),
                ],
            )
        ],
    )


@pytest_asyncio.fixture
async def client(mocker: MockerFixture) -> AsyncIterator[AsyncClient]:
    """ASGI test client with sources + run_layer1 stubbed."""
    # `run_layer1` is the only thing the route does for data — stub it.
    mocker.patch.object(
        macro_routes,
        "run_layer1",
        new=mocker.AsyncMock(return_value=_fake_layer1()),
    )

    # Override source dependencies so FastAPI doesn't instantiate them
    # (and so the real FRED/yfinance keys aren't required).
    fred_stub = mocker.MagicMock()
    yfin_stub = mocker.MagicMock()
    app.dependency_overrides[dependencies.get_fred_source] = lambda: fred_stub
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yfin_stub

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()


# ===== Default (no synthesis) =====


@pytest.mark.asyncio
async def test_macro_current_default_omits_synthesis(client: AsyncClient) -> None:
    resp = await client.get("/macro/current")

    assert resp.status_code == 200
    body = resp.json()
    assert body["layer"] == "macro"
    assert body["regime"] == "risk_on"
    assert body["score"] == 0.85
    # synthesis_md is present (declared on the response model) but null.
    assert body["synthesis_md"] is None


@pytest.mark.asyncio
async def test_macro_current_explicit_false_omits_synthesis(
    client: AsyncClient, mocker: MockerFixture
) -> None:
    spy = mocker.patch.object(
        macro_routes,
        "synthesize_macro_regime",
        new=mocker.AsyncMock(),
    )

    resp = await client.get("/macro/current?synthesis=false")

    assert resp.status_code == 200
    assert resp.json()["synthesis_md"] is None
    spy.assert_not_awaited()


# ===== synthesis=true =====


@pytest.mark.asyncio
async def test_macro_current_with_synthesis_attaches_markdown(
    client: AsyncClient, mocker: MockerFixture
) -> None:
    synthesis_text = (
        "**Tesis principal**\nRégimen risk-on con HY spreads ajustados.\n\n"
        "**Lo que más pesa**\n- HY spreads en 320bp.\n\n"
        "**Confianza**: Alta. La convergencia es clara."
    )
    fake = mocker.patch.object(
        macro_routes,
        "synthesize_macro_regime",
        new=mocker.AsyncMock(return_value=synthesis_text),
    )

    resp = await client.get("/macro/current?synthesis=true")

    assert resp.status_code == 200
    body = resp.json()
    assert body["synthesis_md"] == synthesis_text
    # Layer data is preserved alongside the synthesis
    assert body["score"] == 0.85
    assert body["regime"] == "risk_on"

    fake.assert_awaited_once()
    # synthesize_macro_regime is called with the LayerScore from run_layer1
    arg = fake.await_args.args[0]
    assert arg.layer == "macro"
    assert arg.score == 0.85


@pytest.mark.asyncio
async def test_macro_current_synthesis_failure_returns_502(
    client: AsyncClient, mocker: MockerFixture
) -> None:
    from src.ai.client import AIClientError

    mocker.patch.object(
        macro_routes,
        "synthesize_macro_regime",
        new=mocker.AsyncMock(side_effect=AIClientError("Gemini exploded")),
    )

    resp = await client.get("/macro/current?synthesis=true")

    assert resp.status_code == 502
    assert "synthesis layer failed" in resp.json()["detail"]
