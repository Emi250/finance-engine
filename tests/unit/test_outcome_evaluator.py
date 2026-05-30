"""Unit tests for `src.outcomes.evaluator.OutcomeEvaluator`.

Strategy: in-memory SQLite for `DBDecision` rows, tmp_path JSONL store,
and a `YFinanceSource` whose `fetch_price_at_date` is replaced with a
parametrizable async stub. No real network.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from src.db.models import ActionType as DBActionType
from src.db.models import Base
from src.db.models import Decision as DBDecision
from src.outcomes.evaluator import ABANDON_AFTER_DAYS, OutcomeEvaluator
from src.outcomes.models import OutcomeWindow
from src.outcomes.store import OutcomeStore


@pytest_asyncio.fixture
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield factory
    finally:
        await engine.dispose()


async def _plant_decision(
    factory: async_sessionmaker[AsyncSession],
    *,
    ticker: str,
    action: DBActionType,
    created_at: datetime,
    entry_price: float | None = 100.0,
    pre_overlay: DBActionType | None = None,
) -> datetime:
    async with factory() as session:
        row = DBDecision(
            ticker=ticker,
            date=created_at.date(),
            total_score=0.5,
            action=action,
            pre_overlay_action=pre_overlay or action,
            position_size=5.0,
            entry_price=entry_price,
            pillar_scores={"smart_money": 0.4, "valuation": -0.1},
            created_at=created_at,
        )
        session.add(row)
        await session.commit()
        return row.created_at


def _stub_yf(
    prices: dict[tuple[str, date], tuple[Decimal, date] | None],
    *,
    default: tuple[Decimal, date] | None | str = "missing",
) -> Any:
    """Build a mock `YFinanceSource` with a controllable `fetch_price_at_date`.

    `prices` maps (ticker, target_date) → result. If a key is missing and
    `default == "missing"`, the call raises AssertionError to keep tests
    honest; pass `default=None` or a tuple to allow fall-through.
    """
    yf = AsyncMock()

    async def _fetch(ticker: str, target: date) -> tuple[Decimal, date] | None:
        key = (ticker.upper(), target)
        if key in prices:
            return prices[key]
        if default == "missing":
            raise AssertionError(f"unexpected fetch_price_at_date {key}")
        return default  # type: ignore[return-value]

    yf.fetch_price_at_date = _fetch
    return yf


def _build_evaluator(
    tmp_path: Path,
    factory: async_sessionmaker[AsyncSession],
    yf: Any,
) -> tuple[OutcomeEvaluator, OutcomeStore]:
    store = OutcomeStore(tmp_path)
    return OutcomeEvaluator(store, yf, factory), store


# ===== ensure_outcome_exists =====


@pytest.mark.asyncio
async def test_ensure_outcome_exists_creates_skeleton(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    ts = datetime(2026, 4, 1, 12, tzinfo=UTC)
    await _plant_decision(
        session_factory, ticker="MSFT", action=DBActionType.STRONG_BUY, created_at=ts
    )
    evaluator, store = _build_evaluator(tmp_path, session_factory, _stub_yf({}))

    outcome = await evaluator.ensure_outcome_exists("MSFT", ts)
    assert outcome.ticker == "MSFT"
    assert set(outcome.windows) == {OutcomeWindow.D30, OutcomeWindow.D60, OutcomeWindow.D90}
    assert outcome.windows[OutcomeWindow.D30].target_date == date(2026, 5, 1)
    assert outcome.windows[OutcomeWindow.D90].target_date == date(2026, 6, 30)
    assert outcome.windows[OutcomeWindow.D30].hit_threshold_used == 0.01
    assert outcome.is_complete is False

    # Persisted to disk.
    fetched = await store.get("MSFT", ts)
    assert fetched is not None


@pytest.mark.asyncio
async def test_ensure_outcome_exists_is_idempotent(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    ts = datetime(2026, 4, 1, 12, tzinfo=UTC)
    await _plant_decision(session_factory, ticker="MSFT", action=DBActionType.BUY, created_at=ts)
    evaluator, store = _build_evaluator(tmp_path, session_factory, _stub_yf({}))

    first = await evaluator.ensure_outcome_exists("MSFT", ts)
    second = await evaluator.ensure_outcome_exists("MSFT", ts)
    assert first.model_dump_json() == second.model_dump_json()
    assert len(await store.list_for_ticker("MSFT")) == 1


@pytest.mark.asyncio
async def test_ensure_outcome_exists_missing_row_raises(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    evaluator, _ = _build_evaluator(tmp_path, session_factory, _stub_yf({}))
    with pytest.raises(LookupError):
        await evaluator.ensure_outcome_exists("GHOST", datetime(2026, 4, 1, tzinfo=UTC))


@pytest.mark.asyncio
async def test_ensure_outcome_exists_no_entry_price_raises(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    ts = datetime(2026, 4, 1, tzinfo=UTC)
    await _plant_decision(
        session_factory,
        ticker="MSFT",
        action=DBActionType.HOLD,
        created_at=ts,
        entry_price=None,
    )
    evaluator, _ = _build_evaluator(tmp_path, session_factory, _stub_yf({}))
    with pytest.raises(ValueError):
        await evaluator.ensure_outcome_exists("MSFT", ts)


# ===== evaluate_window =====


@pytest.mark.asyncio
async def test_evaluate_window_with_valid_prices_fills_metric(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    decision_ts = datetime(2026, 4, 1, 12, tzinfo=UTC)
    await _plant_decision(
        session_factory,
        ticker="MSFT",
        action=DBActionType.BUY,
        created_at=decision_ts,
        entry_price=400.0,
    )
    target_d30 = decision_ts.date() + timedelta(days=30)
    yf = _stub_yf(
        {
            ("MSFT", target_d30): (Decimal("440"), target_d30),
            ("SPY", target_d30): (Decimal("525"), target_d30),
            ("SPY", decision_ts.date()): (Decimal("500"), decision_ts.date()),
        }
    )
    evaluator, _ = _build_evaluator(tmp_path, session_factory, yf)

    await evaluator.ensure_outcome_exists("MSFT", decision_ts)
    now = datetime(2026, 5, 2, tzinfo=UTC)
    metric = await evaluator.evaluate_window("MSFT", decision_ts, OutcomeWindow.D30, now=now)

    assert metric.evaluated_at == now
    assert metric.price_at_target == Decimal("440")
    assert metric.return_pct == pytest.approx(0.10)
    assert metric.spy_return_pct == pytest.approx(0.05)
    assert metric.alpha_pct == pytest.approx(0.05)
    assert metric.hit is True  # BUY needs alpha > 0


@pytest.mark.asyncio
async def test_evaluate_window_pending_when_ticker_price_missing_recent(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    """If ticker fetch returns None and we're still within the abandon window, stay pending."""
    decision_ts = datetime(2026, 4, 1, tzinfo=UTC)
    await _plant_decision(
        session_factory, ticker="MSFT", action=DBActionType.BUY, created_at=decision_ts
    )
    target_d30 = decision_ts.date() + timedelta(days=30)
    yf = _stub_yf(
        {
            ("MSFT", target_d30): None,  # no price for ticker
            ("SPY", target_d30): (Decimal("500"), target_d30),
            ("SPY", decision_ts.date()): (Decimal("490"), decision_ts.date()),
        }
    )
    evaluator, _ = _build_evaluator(tmp_path, session_factory, yf)
    await evaluator.ensure_outcome_exists("MSFT", decision_ts)

    # Now is exactly target_date — well within ABANDON_AFTER_DAYS.
    metric = await evaluator.evaluate_window(
        "MSFT", decision_ts, OutcomeWindow.D30, now=datetime(2026, 5, 1, 23, tzinfo=UTC)
    )
    assert metric.evaluated_at is None
    assert metric.price_at_target is None


@pytest.mark.asyncio
async def test_evaluate_window_abandons_after_grace_period(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    decision_ts = datetime(2026, 4, 1, tzinfo=UTC)
    await _plant_decision(
        session_factory, ticker="MSFT", action=DBActionType.BUY, created_at=decision_ts
    )
    target_d30 = decision_ts.date() + timedelta(days=30)
    yf = _stub_yf(
        {
            ("MSFT", target_d30): None,
            ("SPY", target_d30): (Decimal("500"), target_d30),
            ("SPY", decision_ts.date()): (Decimal("490"), decision_ts.date()),
        }
    )
    evaluator, _ = _build_evaluator(tmp_path, session_factory, yf)
    await evaluator.ensure_outcome_exists("MSFT", decision_ts)

    too_late = datetime(2026, 5, 1, tzinfo=UTC) + timedelta(days=ABANDON_AFTER_DAYS + 1)
    metric = await evaluator.evaluate_window("MSFT", decision_ts, OutcomeWindow.D30, now=too_late)
    assert metric.evaluated_at == too_late
    assert metric.price_at_target is None
    assert metric.hit is None
    assert metric.return_pct is None


@pytest.mark.asyncio
async def test_evaluate_window_pending_when_spy_missing(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    decision_ts = datetime(2026, 4, 1, tzinfo=UTC)
    await _plant_decision(
        session_factory, ticker="MSFT", action=DBActionType.BUY, created_at=decision_ts
    )
    target_d30 = decision_ts.date() + timedelta(days=30)
    yf = _stub_yf(
        {
            ("MSFT", target_d30): (Decimal("420"), target_d30),
            ("SPY", target_d30): None,  # SPY missing
            ("SPY", decision_ts.date()): (Decimal("490"), decision_ts.date()),
        }
    )
    evaluator, _ = _build_evaluator(tmp_path, session_factory, yf)
    await evaluator.ensure_outcome_exists("MSFT", decision_ts)

    metric = await evaluator.evaluate_window(
        "MSFT", decision_ts, OutcomeWindow.D30, now=datetime(2026, 5, 1, 23, tzinfo=UTC)
    )
    assert metric.evaluated_at is None  # still pending


@pytest.mark.asyncio
async def test_evaluate_window_hold_action_hit_stays_none(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    decision_ts = datetime(2026, 4, 1, tzinfo=UTC)
    await _plant_decision(
        session_factory,
        ticker="MSFT",
        action=DBActionType.HOLD,
        created_at=decision_ts,
        entry_price=400.0,
    )
    target_d30 = decision_ts.date() + timedelta(days=30)
    yf = _stub_yf(
        {
            ("MSFT", target_d30): (Decimal("440"), target_d30),
            ("SPY", target_d30): (Decimal("525"), target_d30),
            ("SPY", decision_ts.date()): (Decimal("500"), decision_ts.date()),
        }
    )
    evaluator, _ = _build_evaluator(tmp_path, session_factory, yf)
    await evaluator.ensure_outcome_exists("MSFT", decision_ts)

    metric = await evaluator.evaluate_window(
        "MSFT", decision_ts, OutcomeWindow.D30, now=datetime(2026, 5, 1, 23, tzinfo=UTC)
    )
    assert metric.evaluated_at is not None
    assert metric.alpha_pct == pytest.approx(0.05)
    assert metric.hit is None  # HOLD = skip


# ===== run_evaluation_cycle =====


@pytest.mark.asyncio
async def test_run_evaluation_cycle_processes_only_matured_windows(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    now = datetime(2026, 6, 1, 12, tzinfo=UTC)
    # 95d old: all 3 windows matured.
    ts_old = now - timedelta(days=95)
    # 35d old: D30 matured.
    ts_mid = now - timedelta(days=35)
    await _plant_decision(
        session_factory, ticker="MSFT", action=DBActionType.BUY, created_at=ts_old
    )
    await _plant_decision(
        session_factory, ticker="MSFT", action=DBActionType.BUY, created_at=ts_mid
    )

    def _spy_at(d: date, base: float = 500.0) -> tuple[Decimal, date]:
        return Decimal(str(base + (d.toordinal() % 7))), d

    def _msft_at(d: date) -> tuple[Decimal, date]:
        return Decimal(str(110 + (d.toordinal() % 5))), d

    prices: dict[tuple[str, date], tuple[Decimal, date] | None] = {}
    for ts in (ts_old, ts_mid):
        for window in OutcomeWindow:
            target = ts.date() + timedelta(days=window.days)
            prices[("MSFT", target)] = _msft_at(target)
            prices[("SPY", target)] = _spy_at(target)
        prices[("SPY", ts.date())] = _spy_at(ts.date(), base=490.0)

    yf = _stub_yf(prices, default=None)
    evaluator, store = _build_evaluator(tmp_path, session_factory, yf)
    await evaluator.ensure_outcome_exists("MSFT", ts_old)
    await evaluator.ensure_outcome_exists("MSFT", ts_mid)

    report = await evaluator.run_evaluation_cycle(now=now)
    assert report.evaluated_count == 4  # 3 from old + 1 from mid
    assert report.errors == []

    old_outcome = await store.get("MSFT", ts_old)
    mid_outcome = await store.get("MSFT", ts_mid)
    assert old_outcome is not None and mid_outcome is not None
    assert all(m.evaluated_at is not None for m in old_outcome.windows.values())
    assert old_outcome.is_complete is True
    assert old_outcome.final_state == "evaluated"
    assert mid_outcome.windows[OutcomeWindow.D30].evaluated_at is not None
    assert mid_outcome.windows[OutcomeWindow.D60].evaluated_at is None
    assert mid_outcome.windows[OutcomeWindow.D90].evaluated_at is None
    assert mid_outcome.is_complete is False


@pytest.mark.asyncio
async def test_run_evaluation_cycle_does_not_revisit_evaluated_windows(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    now = datetime(2026, 6, 1, 12, tzinfo=UTC)
    ts = now - timedelta(days=95)
    await _plant_decision(session_factory, ticker="MSFT", action=DBActionType.BUY, created_at=ts)

    prices: dict[tuple[str, date], tuple[Decimal, date] | None] = {}
    for window in OutcomeWindow:
        target = ts.date() + timedelta(days=window.days)
        prices[("MSFT", target)] = (Decimal("110"), target)
        prices[("SPY", target)] = (Decimal("510"), target)
    prices[("SPY", ts.date())] = (Decimal("500"), ts.date())

    yf = _stub_yf(prices, default=None)
    evaluator, store = _build_evaluator(tmp_path, session_factory, yf)
    await evaluator.ensure_outcome_exists("MSFT", ts)

    first = await evaluator.run_evaluation_cycle(now=now)
    assert first.evaluated_count == 3

    # Second pass should be a no-op (everything is already evaluated).
    second = await evaluator.run_evaluation_cycle(now=now + timedelta(hours=1))
    assert second.evaluated_count == 0
    assert second.pending_count == 0
    assert second.abandoned_count == 0


@pytest.mark.asyncio
async def test_run_evaluation_cycle_handles_source_errors_gracefully(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    from src.sources.base import SourceError

    now = datetime(2026, 6, 1, 12, tzinfo=UTC)
    ts = now - timedelta(days=95)
    await _plant_decision(session_factory, ticker="MSFT", action=DBActionType.BUY, created_at=ts)

    yf_raise: Any = AsyncMock()

    async def _raise(*_: Any, **__: Any) -> Any:
        raise SourceError("yahoo is having a bad day")

    yf_raise.fetch_price_at_date = _raise
    evaluator, store = _build_evaluator(tmp_path, session_factory, yf_raise)
    await evaluator.ensure_outcome_exists("MSFT", ts)

    report = await evaluator.run_evaluation_cycle(now=now)
    assert len(report.errors) >= 1
    assert report.evaluated_count == 0


@pytest.mark.asyncio
async def test_finalize_marks_abandoned_when_any_window_has_no_price(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    now = datetime(2026, 7, 1, 12, tzinfo=UTC)
    ts = now - timedelta(days=100)  # well past the 90+5 grace period
    await _plant_decision(session_factory, ticker="MSFT", action=DBActionType.BUY, created_at=ts)

    target_d30 = ts.date() + timedelta(days=30)
    target_d60 = ts.date() + timedelta(days=60)
    target_d90 = ts.date() + timedelta(days=90)
    prices: dict[tuple[str, date], tuple[Decimal, date] | None] = {
        ("MSFT", target_d30): (Decimal("110"), target_d30),
        ("MSFT", target_d60): None,  # abandoned
        ("MSFT", target_d90): (Decimal("115"), target_d90),
        ("SPY", target_d30): (Decimal("510"), target_d30),
        ("SPY", target_d60): (Decimal("520"), target_d60),
        ("SPY", target_d90): (Decimal("530"), target_d90),
        ("SPY", ts.date()): (Decimal("500"), ts.date()),
    }
    yf = _stub_yf(prices, default=None)
    evaluator, store = _build_evaluator(tmp_path, session_factory, yf)
    await evaluator.ensure_outcome_exists("MSFT", ts)

    report = await evaluator.run_evaluation_cycle(now=now)
    assert report.evaluated_count == 2
    assert report.abandoned_count == 1

    outcome = await store.get("MSFT", ts)
    assert outcome is not None
    assert outcome.is_complete is True
    assert outcome.final_state == "abandoned"


# ===== Decimal precision sanity =====


@pytest.mark.asyncio
async def test_pct_change_handles_decimal_inputs(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    decision_ts = datetime(2026, 4, 1, tzinfo=UTC)
    await _plant_decision(
        session_factory,
        ticker="NVDA",
        action=DBActionType.BUY,
        created_at=decision_ts,
        entry_price=890.50,
    )
    target = decision_ts.date() + timedelta(days=30)
    yf = _stub_yf(
        {
            ("NVDA", target): (Decimal("979.55"), target),
            ("SPY", target): (Decimal("510.00"), target),
            ("SPY", decision_ts.date()): (Decimal("500.00"), decision_ts.date()),
        }
    )
    evaluator, _ = _build_evaluator(tmp_path, session_factory, yf)
    await evaluator.ensure_outcome_exists("NVDA", decision_ts)

    metric = await evaluator.evaluate_window(
        "NVDA", decision_ts, OutcomeWindow.D30, now=datetime(2026, 5, 2, tzinfo=UTC)
    )
    assert metric.return_pct == pytest.approx(0.10, abs=0.001)
    assert metric.spy_return_pct == pytest.approx(0.02)


# ===== Fixture cleanup =====


def _drain(_: Callable[[], Any]) -> None:
    """Placeholder noop to keep file tidy if more helpers are added later."""
    return None
