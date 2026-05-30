"""Tests for the replay engine (Pass 2)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import uuid4

import pytest
from src.backtest.models import (
    BacktestSnapshotPayload,
    DataQualityStatus,
)
from src.backtest.replay import replay_snapshot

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
