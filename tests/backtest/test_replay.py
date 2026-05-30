"""Tests for the replay engine (Pass 2)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select
from src.backtest.models import (
    BacktestSnapshotPayload,
    DataQualityStatus,
)
from src.backtest.replay import replay_run, replay_snapshot

# ----- Task 5.1: replay_snapshot -----


@pytest.mark.asyncio
async def test_replay_snapshot_returns_decision_payload() -> None:
    payload = BacktestSnapshotPayload(
        run_id=uuid4(),
        ticker="MSFT",
        as_of_date=date(2024, 1, 8),
        decision_input={
            "ticker": "MSFT",
            "etf_bypass": False,
            "ohlcv": [],
            "macro.yield_curve": 4.1,
        },
        data_quality={"macro.yield_curve": DataQualityStatus.OK},
        built_at=datetime.now(UTC),
    )
    snapshot_id = uuid4()
    decision_payload = await replay_snapshot(payload, snapshot_id, weights_override=None)
    assert decision_payload.ticker == "MSFT"
    assert decision_payload.action in {
        "STRONG_BUY",
        "BUY",
        "ACCUMULATE",
        "HOLD",
        "TRIM",
        "SELL",
        "STRONG_SELL",
    }
    assert decision_payload.snapshot_id == snapshot_id
    assert decision_payload.run_id == payload.run_id
    assert decision_payload.as_of_date == date(2024, 1, 8)


@pytest.mark.asyncio
async def test_replay_snapshot_handles_etf_bypass() -> None:
    """ETF snapshots skip Layer 2 — replay should still produce a valid action."""
    payload = BacktestSnapshotPayload(
        run_id=uuid4(),
        ticker="SPY",
        as_of_date=date(2024, 1, 8),
        decision_input={
            "ticker": "SPY",
            "etf_bypass": True,
            "ohlcv": [],
            "macro.yield_curve": 4.1,
        },
        data_quality={"macro.yield_curve": DataQualityStatus.OK},
        built_at=datetime.now(UTC),
    )
    decision_payload = await replay_snapshot(payload, uuid4(), weights_override=None)
    assert decision_payload.ticker == "SPY"
    # ETF Layer 2 is bypassed → layer2_score==0 by construction.
    assert decision_payload.layer2_score == 0.0


# ----- Task 5.2: replay_run -----


async def _seed_run_with_snapshots(db_session) -> UUID:  # type: ignore[no-untyped-def]
    """Insert a run + 2 snapshots into the test DB and return run_id."""
    from src.db.models import BacktestRunRow, BacktestSnapshotRow

    run = BacktestRunRow(
        started_at=datetime.now(UTC),
        date_from=date(2024, 1, 8),
        date_to=date(2024, 1, 15),
        cadence="weekly",
        universe=["MSFT"],
        weights_version="live-default",
        engine_version="test",
        status="completed",
    )
    db_session.add(run)
    await db_session.flush()

    for as_of in (date(2024, 1, 8), date(2024, 1, 15)):
        db_session.add(
            BacktestSnapshotRow(
                run_id=run.id,
                ticker="MSFT",
                as_of_date=as_of,
                decision_input={
                    "ticker": "MSFT",
                    "etf_bypass": False,
                    "ohlcv": [],
                    "macro.yield_curve": 4.1,
                },
                data_quality={"macro.yield_curve": "ok"},
                built_at=datetime.now(UTC),
            )
        )
    await db_session.commit()
    return run.id


@pytest.mark.asyncio
async def test_replay_run_writes_decisions(db_session) -> None:  # type: ignore[no-untyped-def]
    from src.db.models import BacktestDecisionRow

    run_id = await _seed_run_with_snapshots(db_session)

    written = await replay_run(run_id, db_session, weights_override=None)
    assert written == 2

    count = await db_session.scalar(
        select(func.count())
        .select_from(BacktestDecisionRow)
        .where(BacktestDecisionRow.run_id == run_id)
    )
    assert count == 2


@pytest.mark.asyncio
async def test_replay_run_is_idempotent(db_session) -> None:  # type: ignore[no-untyped-def]
    """A second invocation must not double-write decisions."""
    from src.db.models import BacktestDecisionRow

    run_id = await _seed_run_with_snapshots(db_session)

    first = await replay_run(run_id, db_session, weights_override=None)
    second = await replay_run(run_id, db_session, weights_override=None)

    count = await db_session.scalar(
        select(func.count())
        .select_from(BacktestDecisionRow)
        .where(BacktestDecisionRow.run_id == run_id)
    )

    assert first == 2
    assert second == 0  # nothing new to write the second time
    assert count == 2
