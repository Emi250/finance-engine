"""Tests for the evaluator (Pass 3)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import UUID

import pytest
from sqlalchemy import func, select
from src.backtest.evaluator import compute_outcome, evaluate_run

# ----- Task 6.1: compute_outcome (pure) -----


def test_buy_hits_when_alpha_positive() -> None:
    out = compute_outcome(
        action="BUY",
        entry_price=100.0,
        target_price=110.0,
        spy_entry=400.0,
        spy_target=402.0,
        window_days=30,
        target_date=date(2024, 2, 7),
        truncated=False,
    )
    assert out.ticker_return == pytest.approx(0.10)
    assert out.spy_return == pytest.approx(0.005)
    assert out.alpha == pytest.approx(0.095, abs=1e-3)
    assert out.hit is True
    assert out.truncated is False


def test_sell_hits_when_underperforms() -> None:
    out = compute_outcome(
        action="SELL",
        entry_price=100.0,
        target_price=95.0,
        spy_entry=400.0,
        spy_target=410.0,
        window_days=30,
        target_date=date(2024, 2, 7),
        truncated=False,
    )
    # ticker_return=-0.05, spy_return=+0.025, alpha=-0.075 → SELL hit (alpha < -0.01).
    assert out.hit is True


def test_hold_threshold() -> None:
    out = compute_outcome(
        action="HOLD",
        entry_price=100.0,
        target_price=102.0,
        spy_entry=400.0,
        spy_target=402.0,
        window_days=30,
        target_date=date(2024, 2, 7),
        truncated=False,
    )
    # ticker_return=0.02, spy_return=0.005, alpha=0.015 → |alpha|=0.015 < 0.02 → hit.
    # HOLD = correct iff |alpha| < HOLD-band threshold (±2pp).
    assert out.hit is True


def test_truncated_window_returns_none_metrics() -> None:
    out = compute_outcome(
        action="BUY",
        entry_price=100.0,
        target_price=None,
        spy_entry=400.0,
        spy_target=None,
        window_days=90,
        target_date=date(2025, 1, 1),
        truncated=True,
    )
    assert out.truncated is True
    assert out.ticker_return is None
    assert out.spy_return is None
    assert out.alpha is None
    assert out.hit is None
    assert out.price_at_entry == 100.0
    assert out.price_at_target is None


# ----- Task 6.2: evaluate_run (driver) -----


class _MockPriceSource:
    """Stub price source: returns a deterministic close based on (ticker, date)."""

    def __init__(self, prices: dict[tuple[str, date], float]) -> None:
        self._prices = prices
        self.calls: list[tuple[str, date]] = []

    async def fetch_close(self, ticker: str, on_date: date) -> float | None:
        self.calls.append((ticker, on_date))
        return self._prices.get((ticker, on_date))


async def _seed_run_with_decisions(db_session) -> UUID:  # type: ignore[no-untyped-def]
    """Seed a run + 1 snapshot + 2 decisions for the same snapshot date.

    The plan calls for "2 decisions × 3 windows = 6 outcomes". We seed two
    decisions (MSFT + NVDA) on a single as_of_date so the test asserts the
    per-decision fan-out without depending on multi-date plumbing.
    """
    from src.db.models import (
        BacktestDecisionRow,
        BacktestRunRow,
        BacktestSnapshotRow,
    )

    # date_to is far enough that none of the 30/60/90d windows get truncated.
    run = BacktestRunRow(
        started_at=datetime.now(UTC),
        date_from=date(2024, 1, 8),
        date_to=date(2024, 12, 31),
        cadence="weekly",
        universe=["MSFT", "NVDA"],
        weights_version="live-default",
        engine_version="test",
        status="completed",
    )
    db_session.add(run)
    await db_session.flush()

    snap = BacktestSnapshotRow(
        run_id=run.id,
        ticker="MSFT",
        as_of_date=date(2024, 1, 8),
        decision_input={"ticker": "MSFT", "etf_bypass": False},
        data_quality={},
        built_at=datetime.now(UTC),
    )
    db_session.add(snap)
    await db_session.flush()

    for ticker in ("MSFT", "NVDA"):
        db_session.add(
            BacktestDecisionRow(
                snapshot_id=snap.id,
                run_id=run.id,
                ticker=ticker,
                as_of_date=date(2024, 1, 8),
                layer1_score=0.1,
                layer2_score=0.2,
                layer3_score=0.3,
                total_score=0.6,
                action="BUY",
                pillars={},
                decided_at=datetime.now(UTC),
            )
        )
    await db_session.commit()
    return run.id


@pytest.fixture
def mock_price_source() -> _MockPriceSource:
    entry = date(2024, 1, 8)
    return _MockPriceSource(
        {
            # entry-date closes
            ("MSFT", entry): 100.0,
            ("NVDA", entry): 50.0,
            ("SPY", entry): 400.0,
            # 30d targets
            ("MSFT", date(2024, 2, 7)): 110.0,
            ("NVDA", date(2024, 2, 7)): 55.0,
            ("SPY", date(2024, 2, 7)): 402.0,
            # 60d targets
            ("MSFT", date(2024, 3, 8)): 115.0,
            ("NVDA", date(2024, 3, 8)): 60.0,
            ("SPY", date(2024, 3, 8)): 405.0,
            # 90d targets
            ("MSFT", date(2024, 4, 7)): 120.0,
            ("NVDA", date(2024, 4, 7)): 65.0,
            ("SPY", date(2024, 4, 7)): 410.0,
        }
    )


@pytest.mark.asyncio
async def test_evaluate_run_creates_3_outcomes_per_decision(  # type: ignore[no-untyped-def]
    db_session, mock_price_source: _MockPriceSource
) -> None:
    from src.db.models import BacktestOutcomeRow

    run_id = await _seed_run_with_decisions(db_session)

    written = await evaluate_run(run_id, db=db_session, price_source=mock_price_source)
    assert written == 6  # 2 decisions × 3 windows

    count = await db_session.scalar(
        select(func.count())
        .select_from(BacktestOutcomeRow)
        .where(BacktestOutcomeRow.run_id == run_id)
    )
    assert count == 6


@pytest.mark.asyncio
async def test_evaluate_run_is_idempotent(  # type: ignore[no-untyped-def]
    db_session, mock_price_source: _MockPriceSource
) -> None:
    from src.db.models import BacktestOutcomeRow

    run_id = await _seed_run_with_decisions(db_session)

    first = await evaluate_run(run_id, db=db_session, price_source=mock_price_source)
    second = await evaluate_run(run_id, db=db_session, price_source=mock_price_source)

    count = await db_session.scalar(
        select(func.count())
        .select_from(BacktestOutcomeRow)
        .where(BacktestOutcomeRow.run_id == run_id)
    )

    assert first == 6
    assert second == 0  # all outcomes already exist
    assert count == 6


@pytest.mark.asyncio
async def test_evaluate_run_marks_truncated_when_window_past_date_to(  # type: ignore[no-untyped-def]
    db_session,
) -> None:
    """If `as_of_date + window > run.date_to`, the outcome is truncated and
    no target-date fetch is attempted."""
    from src.db.models import (
        BacktestDecisionRow,
        BacktestOutcomeRow,
        BacktestRunRow,
        BacktestSnapshotRow,
    )

    # date_to only 10 days past as_of → all three windows truncate.
    run = BacktestRunRow(
        started_at=datetime.now(UTC),
        date_from=date(2024, 1, 8),
        date_to=date(2024, 1, 18),
        cadence="weekly",
        universe=["MSFT"],
        weights_version="live-default",
        engine_version="test",
        status="completed",
    )
    db_session.add(run)
    await db_session.flush()
    snap = BacktestSnapshotRow(
        run_id=run.id,
        ticker="MSFT",
        as_of_date=date(2024, 1, 8),
        decision_input={"ticker": "MSFT"},
        data_quality={},
        built_at=datetime.now(UTC),
    )
    db_session.add(snap)
    await db_session.flush()
    db_session.add(
        BacktestDecisionRow(
            snapshot_id=snap.id,
            run_id=run.id,
            ticker="MSFT",
            as_of_date=date(2024, 1, 8),
            layer1_score=0.0,
            layer2_score=0.0,
            layer3_score=0.0,
            total_score=0.0,
            action="BUY",
            pillars={},
            decided_at=datetime.now(UTC),
        )
    )
    await db_session.commit()

    # Entry prices available; target_date fetches should never be invoked.
    ps = _MockPriceSource(
        {
            ("MSFT", date(2024, 1, 8)): 100.0,
            ("SPY", date(2024, 1, 8)): 400.0,
        }
    )
    written = await evaluate_run(run.id, db=db_session, price_source=ps)
    assert written == 3

    rows = (
        (
            await db_session.execute(
                select(BacktestOutcomeRow).where(BacktestOutcomeRow.run_id == run.id)
            )
        )
        .scalars()
        .all()
    )
    assert len(rows) == 3
    for row in rows:
        assert row.truncated is True
        assert row.alpha is None
        assert row.hit is None
    # Confirm no extra fetches for target dates.
    assert all(d == date(2024, 1, 8) for _t, d in ps.calls)
