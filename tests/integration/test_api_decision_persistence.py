"""Integration tests for `/decision` persistence + the delta + /latest + /history endpoints.

These exercise the full `compute_decision` pipeline against the in-memory
SQLite test DB (via the `db_session` fixture in `tests/conftest.py`), with
the external sources mocked. The persistence layer is real — rows are
written to and read from the test DB, so we catch breakage in
`persist_decision`, the delta logic, and the read endpoints together.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from src.api import dependencies
from src.api.main import app
from src.db.session import get_session
from src.sources.fred import FredObservation, FredSeries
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

# ---------- Shared source-mock helpers (copied from the layer2/3 tests) ----------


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


def _make_fred_stub() -> MagicMock:
    stub = MagicMock()

    class _Ctx:
        async def __aenter__(self) -> object:
            return MagicMock()

        async def __aexit__(self, *_a: object) -> bool:
            return False

    stub.client = MagicMock(return_value=_Ctx())

    def _series(val: float, sid: str) -> FredSeries:
        return FredSeries(
            series_id=sid,
            observations=[FredObservation(date=date(2026, 5, 1), value=val)],
        )

    stub.fetch_yield_curve_2s10s = AsyncMock(return_value=_series(0.45, "T10Y2Y"))
    stub.fetch_hy_spreads = AsyncMock(return_value=_series(3.2, "BAMLH0A0HYM2"))
    stub.fetch_nfci = AsyncMock(return_value=_series(-0.3, "NFCI"))
    stub.fetch_dgs10_latest = AsyncMock(return_value=4.3)
    return stub


def _make_yfin_stub() -> MagicMock:
    stub = MagicMock()
    daily = _daily(100.0, 10_000_000)
    weekly = _weekly(100.0)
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
    stub.fetch_short_interest = AsyncMock(return_value=ShortInterest(ticker="X"))
    stub.fetch_valuation_info = AsyncMock(return_value=ValuationInfo(ticker="X"))
    stub.fetch_nearest_put_call_ratio = AsyncMock(return_value=None)
    stub.fetch_sector = AsyncMock(return_value="Technology")
    stub.fetch_current_price = AsyncMock(return_value=100.0)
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


def _make_openinsider_stub() -> MagicMock:
    stub = MagicMock()
    stub.fetch_recent_transactions = AsyncMock(return_value=[])
    return stub


def _make_google_trends_stub() -> MagicMock:
    stub = MagicMock()
    stub.fetch_interest_over_time = AsyncMock(return_value=None)
    return stub


def _make_sec_edgar_stub() -> MagicMock:
    """No SEC network in tests — return an empty (mapped, no filings) result."""
    from src.sources.sec_edgar import Sec13DResult

    stub = MagicMock()
    stub.fetch_recent_13d_13g = AsyncMock(
        return_value=Sec13DResult(ticker="MSFT", cik="0000789019", filings=[])
    )
    return stub


@pytest_asyncio.fixture
async def client(db_session: AsyncSession) -> AsyncIterator[AsyncClient]:
    """ASGI test client wired to the in-memory DB session.

    Overrides `get_session` to yield the *same* session across all requests
    in the test so writes from a POST are visible to a subsequent GET. The
    source dependencies are stubbed with the same fakes the unit tests use.
    """
    yfin = _make_yfin_stub()
    fred = _make_fred_stub()
    insider = _make_openinsider_stub()
    trends = _make_google_trends_stub()
    sec_edgar = _make_sec_edgar_stub()

    async def _override_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yfin
    app.dependency_overrides[dependencies.get_fred_source] = lambda: fred
    app.dependency_overrides[dependencies.get_openinsider_source] = lambda: insider
    app.dependency_overrides[dependencies.get_google_trends_source] = lambda: trends
    app.dependency_overrides[dependencies.get_sec_edgar_source] = lambda: sec_edgar

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


# ===== Tests =====


@pytest.mark.asyncio
async def test_first_decision_returns_delta_has_previous_false(client: AsyncClient) -> None:
    resp = await client.get("/tickers/MSFT/decision")
    assert resp.status_code == 200
    body = resp.json()
    assert "delta" in body
    delta = body["delta"]
    assert delta["has_previous"] is False
    assert delta["total_score_delta"] is None
    assert delta["days_since_previous"] is None
    assert delta["pillar_deltas"] == []


@pytest.mark.asyncio
async def test_second_decision_same_ticker_returns_populated_delta(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    """Delta only sees SCHEDULED snapshots — seed one via the DB directly.

    The endpoint default is `persist=False` and even `persist=true`
    writes ON_DEMAND, which the delta query filters out by design. So
    we plant a SCHEDULED row to act as the previous snapshot.
    """
    from datetime import UTC, datetime
    from datetime import date as _date

    from src.db.models import ActionType as DBActionType
    from src.db.models import Decision as DBDecision
    from src.db.models import DecisionSource

    seeded = DBDecision(
        ticker="MSFT",
        date=_date(2026, 5, 27),
        total_score=0.5,
        action=DBActionType.ACCUMULATE,
        position_size=5.0,
        source=DecisionSource.SCHEDULED,
    )
    db_session.add(seeded)
    await db_session.flush()
    seeded.created_at = datetime(2026, 5, 27, 12, 0, tzinfo=UTC)
    await db_session.commit()
    first_score = float(seeded.total_score)

    # Now compute a fresh decision — it should see the SCHEDULED row as previous.
    second = await client.get("/tickers/MSFT/decision")
    assert second.status_code == 200
    delta = second.json()["delta"]
    assert delta["has_previous"] is True
    # Numeric(5,4) rounds to 4 decimals on the DB round-trip, so loosen
    # the tolerance accordingly.
    assert delta["total_score_previous"] == pytest.approx(first_score, abs=1e-4)
    assert delta["days_since_previous"] is not None
    assert delta["days_since_previous"] >= 0


@pytest.mark.asyncio
async def test_latest_returns_snapshot_after_persist(client: AsyncClient) -> None:
    await client.get("/tickers/MSFT/decision?persist=true")
    resp = await client.get("/tickers/MSFT/decision/latest")
    assert resp.status_code == 200
    snap = resp.json()
    assert snap["ticker"] == "MSFT"
    # SPEC §14 new fields must be present (entry_price is one we wired
    # explicitly from raw_signals.current_price).
    assert snap["entry_price"] == pytest.approx(100.0)
    assert snap["pre_overlay_action"] is not None
    assert isinstance(snap["pillar_scores"], dict)
    assert isinstance(snap["portfolio_snapshot"], dict)
    # Default empty portfolio → cash=100k.
    assert snap["portfolio_snapshot"]["cash"] == pytest.approx(100_000.0)


@pytest.mark.asyncio
async def test_latest_returns_404_when_no_history(client: AsyncClient) -> None:
    resp = await client.get("/tickers/MSFT/decision/latest")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_history_orders_newest_first_and_respects_limit(client: AsyncClient) -> None:
    # Seed three snapshots.
    for _ in range(3):
        r = await client.get("/tickers/MSFT/decision?persist=true")
        assert r.status_code == 200

    resp = await client.get("/tickers/MSFT/decision/history?limit=2")
    assert resp.status_code == 200
    rows = resp.json()
    assert len(rows) == 2
    # Most recent first → created_at descending.
    assert rows[0]["created_at"] >= rows[1]["created_at"]
    # All three snapshots exist when no limit is applied.
    full = await client.get("/tickers/MSFT/decision/history")
    assert full.status_code == 200
    assert len(full.json()) >= 3
