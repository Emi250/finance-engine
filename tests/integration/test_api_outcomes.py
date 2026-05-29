"""Integration tests for the outcomes router.

Plants DBDecision rows directly (we don't need the full compute_decision
stack here), seeds outcome skeletons via the evaluator, mocks
`fetch_price_at_date` end-to-end, then exercises the HTTP surface.

Hermetic: in-memory SQLite via the shared `db_session` fixture, tmp_path
for the JSONL store, MagicMock for yfinance.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.api import dependencies
from src.api.main import app
from src.db.models import ActionType as DBActionType
from src.db.models import Decision as DBDecision
from src.db.session import get_session
from src.outcomes.evaluator import OutcomeEvaluator
from src.outcomes.models import OutcomeWindow
from src.outcomes.store import OutcomeStore

# ===== Helpers =====


async def _plant_decision(
    session: AsyncSession,
    *,
    ticker: str,
    action: DBActionType,
    created_at: datetime,
    entry_price: float = 100.0,
    pillar_scores: dict[str, float] | None = None,
) -> None:
    row = DBDecision(
        ticker=ticker,
        date=created_at.date(),
        total_score=0.5,
        action=action,
        pre_overlay_action=action,
        position_size=5.0,
        entry_price=entry_price,
        pillar_scores=pillar_scores or {"smart_money": 0.4},
    )
    session.add(row)
    await session.flush()
    row.created_at = created_at
    await session.commit()


def _build_yf_stub_with_prices(
    decisions: list[tuple[str, datetime, float]],
    *,
    target_return_ticker_pct: float,
    target_return_spy_pct: float,
    abandoned: set[tuple[str, OutcomeWindow]] | None = None,
) -> Any:
    """Async fetcher that maps (ticker, target_date) to deterministic prices.

    `decisions` is a list of `(ticker, decision_ts, entry_price)`. For each
    decision's window targets, the ticker's close is `entry * (1 + return_pct)`
    and SPY moves by `spy_return_pct` from a base of 500 at the decision date.

    `abandoned` is a set of `(ticker, window)` pairs whose price returns
    `None` to simulate delistings.
    """
    abandoned = abandoned or set()
    spy_entry: dict[date, tuple[Decimal, date]] = {}
    ticker_prices: dict[tuple[str, date], tuple[Decimal, date] | None] = {}
    spy_target_prices: dict[date, tuple[Decimal, date]] = {}
    for ticker, decision_ts, entry in decisions:
        anchor = decision_ts.date()
        spy_entry[anchor] = (Decimal("500"), anchor)
        for window in OutcomeWindow:
            target = anchor + timedelta(days=window.days)
            key = (ticker.upper(), target)
            if (ticker, window) in abandoned:
                ticker_prices[key] = None
            else:
                close = Decimal(str(round(entry * (1 + target_return_ticker_pct), 6)))
                ticker_prices[key] = (close, target)
            spy_close = Decimal(str(round(500.0 * (1 + target_return_spy_pct), 6)))
            spy_target_prices[target] = (spy_close, target)

    async def _fetch(ticker: str, target: date) -> tuple[Decimal, date] | None:
        upper = ticker.upper()
        if upper == "SPY":
            if target in spy_entry:
                return spy_entry[target]
            return spy_target_prices.get(target)
        return ticker_prices.get((upper, target))

    return _fetch


@pytest_asyncio.fixture
async def configured_app(
    db_session: AsyncSession, tmp_path: Path
) -> AsyncIterator[tuple[AsyncClient, OutcomeStore, OutcomeEvaluator, MagicMock]]:
    """Wire the API with file-based outcome store + a controllable yfinance stub.

    The stub starts as a no-op (`fetch_price_at_date` returns None) so each
    test can swap it in place via `stub.fetch_price_at_date = ...`.
    """
    store = OutcomeStore(tmp_path)
    yf_stub: Any = MagicMock()
    yf_stub.fetch_price_at_date = AsyncMock(return_value=None)

    # The evaluator opens its own sessions via the factory; for tests we
    # short-circuit by giving it a factory that yields the existing in-memory
    # session, but it expects an async_sessionmaker. Build a real one against
    # the same engine the fixture used.
    engine = db_session.bind  # AsyncEngine
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)  # type: ignore[arg-type]
    evaluator = OutcomeEvaluator(store, yf_stub, factory)

    async def _override_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[dependencies.get_outcome_store] = lambda: store
    app.dependency_overrides[dependencies.get_outcome_evaluator] = lambda: evaluator
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yf_stub

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac, store, evaluator, yf_stub
    app.dependency_overrides.clear()


# ===== Tests =====


@pytest.mark.asyncio
async def test_evaluate_processes_old_decisions_and_leaves_new_pending(
    configured_app: tuple[AsyncClient, OutcomeStore, OutcomeEvaluator, MagicMock],
    db_session: AsyncSession,
) -> None:
    """3 MSFT decisions backdated 100/65/25 days → 3 / 2 / 0 windows evaluated."""
    client, store, evaluator, yf_stub = configured_app
    now = datetime.now(UTC)
    ts_100 = now - timedelta(days=100)
    ts_65 = now - timedelta(days=65)
    ts_25 = now - timedelta(days=25)

    for ts, price in [(ts_100, 400.0), (ts_65, 410.0), (ts_25, 420.0)]:
        await _plant_decision(
            db_session,
            ticker="MSFT",
            action=DBActionType.BUY,
            created_at=ts,
            entry_price=price,
        )

    # Replace the stub with one that has prices for all targets.
    yf_stub.fetch_price_at_date = _build_yf_stub_with_prices(
        [
            ("MSFT", ts_100, 400.0),
            ("MSFT", ts_65, 410.0),
            ("MSFT", ts_25, 420.0),
        ],
        target_return_ticker_pct=0.08,
        target_return_spy_pct=0.02,
    )

    # Seed skeletons for all three.
    for ts in (ts_100, ts_65, ts_25):
        await evaluator.ensure_outcome_exists("MSFT", ts)

    resp = await client.post("/outcomes/evaluate")
    assert resp.status_code == 200
    body = resp.json()
    # Should have evaluated 3 (from ts_100) + 2 (D30+D60 from ts_65) = 5.
    assert body["evaluated_count"] == 5
    assert body["abandoned_count"] == 0

    outcomes = await store.list_for_ticker("MSFT")
    by_ts = {o.decision_timestamp: o for o in outcomes}
    o100 = by_ts[ts_100]
    o65 = by_ts[ts_65]
    o25 = by_ts[ts_25]

    assert all(m.evaluated_at is not None for m in o100.windows.values())
    assert o100.is_complete is True
    assert o100.final_state == "evaluated"

    assert o65.windows[OutcomeWindow.D30].evaluated_at is not None
    assert o65.windows[OutcomeWindow.D60].evaluated_at is not None
    assert o65.windows[OutcomeWindow.D90].evaluated_at is None
    assert o65.is_complete is False

    assert all(m.evaluated_at is None for m in o25.windows.values())


@pytest.mark.asyncio
async def test_summary_hit_rate_buy_action(
    configured_app: tuple[AsyncClient, OutcomeStore, OutcomeEvaluator, MagicMock],
    db_session: AsyncSession,
) -> None:
    """5 BUY decisions; 3 outperform SPY by enough to count as hits.

    BUY threshold is alpha > 0. We craft per-decision returns so 3 beat
    SPY (+5% vs +2%) and 2 lag (+1% vs +2%).
    """
    client, store, evaluator, yf_stub = configured_app
    now = datetime.now(UTC)
    ts_list = [now - timedelta(days=120 + i) for i in range(5)]

    # Plant 5 BUY decisions, each well past D90 so all windows mature.
    for i, ts in enumerate(ts_list):
        await _plant_decision(
            db_session,
            ticker="MSFT",
            action=DBActionType.BUY,
            created_at=ts,
            entry_price=400.0 + i,
        )

    # Build a per-decision price map: first 3 outperform, last 2 lag.
    outperform = _build_yf_stub_with_prices(
        [("MSFT", ts_list[i], 400.0 + i) for i in range(3)],
        target_return_ticker_pct=0.05,
        target_return_spy_pct=0.02,
    )
    lag = _build_yf_stub_with_prices(
        [("MSFT", ts_list[i], 400.0 + i) for i in range(3, 5)],
        target_return_ticker_pct=0.01,
        target_return_spy_pct=0.02,
    )

    async def _combined_fetch(ticker: str, target: date) -> Any:
        result = await outperform(ticker, target)
        if result is not None:
            return result
        return await lag(ticker, target)

    yf_stub.fetch_price_at_date = _combined_fetch

    for ts in ts_list:
        await evaluator.ensure_outcome_exists("MSFT", ts)

    await client.post("/outcomes/evaluate")

    resp = await client.get("/outcomes/summary?action=BUY&window=D30")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["buckets"]) == 1
    bucket = body["buckets"][0]
    assert bucket["action"] == "BUY"
    assert bucket["window"] == "D30"
    assert bucket["n_decisions"] == 5
    assert bucket["n_hits"] == 3
    assert bucket["hit_rate"] == pytest.approx(0.6)


@pytest.mark.asyncio
async def test_summary_no_filter_buckets_by_action(
    configured_app: tuple[AsyncClient, OutcomeStore, OutcomeEvaluator, MagicMock],
    db_session: AsyncSession,
) -> None:
    """Mixed BUY + STRONG_BUY decisions → one bucket per action."""
    client, store, evaluator, yf_stub = configured_app
    now = datetime.now(UTC)
    ts_buy = now - timedelta(days=120)
    ts_strong = now - timedelta(days=125)
    await _plant_decision(
        db_session,
        ticker="MSFT",
        action=DBActionType.BUY,
        created_at=ts_buy,
        entry_price=400.0,
    )
    await _plant_decision(
        db_session,
        ticker="NVDA",
        action=DBActionType.STRONG_BUY,
        created_at=ts_strong,
        entry_price=800.0,
    )

    yf_stub.fetch_price_at_date = _build_yf_stub_with_prices(
        [("MSFT", ts_buy, 400.0), ("NVDA", ts_strong, 800.0)],
        target_return_ticker_pct=0.05,
        target_return_spy_pct=0.02,
    )

    for ticker, ts in [("MSFT", ts_buy), ("NVDA", ts_strong)]:
        await evaluator.ensure_outcome_exists(ticker, ts)

    await client.post("/outcomes/evaluate")
    resp = await client.get("/outcomes/summary")
    assert resp.status_code == 200
    body = resp.json()
    actions_seen = {b["action"] for b in body["buckets"]}
    assert {"BUY", "STRONG_BUY"}.issubset(actions_seen)


@pytest.mark.asyncio
async def test_ticker_outcomes_include_pending_false_filters_incomplete(
    configured_app: tuple[AsyncClient, OutcomeStore, OutcomeEvaluator, MagicMock],
    db_session: AsyncSession,
) -> None:
    client, store, evaluator, yf_stub = configured_app
    now = datetime.now(UTC)
    ts_old = now - timedelta(days=120)
    ts_recent = now - timedelta(days=10)

    for ts, price in [(ts_old, 400.0), (ts_recent, 420.0)]:
        await _plant_decision(
            db_session,
            ticker="MSFT",
            action=DBActionType.BUY,
            created_at=ts,
            entry_price=price,
        )

    yf_stub.fetch_price_at_date = _build_yf_stub_with_prices(
        [("MSFT", ts_old, 400.0), ("MSFT", ts_recent, 420.0)],
        target_return_ticker_pct=0.05,
        target_return_spy_pct=0.02,
    )

    for ts in (ts_old, ts_recent):
        await evaluator.ensure_outcome_exists("MSFT", ts)
    await client.post("/outcomes/evaluate")

    resp_all = await client.get("/tickers/MSFT/outcomes?include_pending=true")
    resp_done = await client.get("/tickers/MSFT/outcomes?include_pending=false")
    assert resp_all.status_code == 200
    assert resp_done.status_code == 200

    assert len(resp_all.json()) == 2
    assert len(resp_done.json()) == 1
    assert resp_done.json()[0]["is_complete"] is True


@pytest.mark.asyncio
async def test_get_outcomes_for_non_watchlist_ticker_404(
    configured_app: tuple[AsyncClient, OutcomeStore, OutcomeEvaluator, MagicMock],
) -> None:
    client, *_ = configured_app
    resp = await client.get("/tickers/AAPL/outcomes")
    assert resp.status_code == 404
