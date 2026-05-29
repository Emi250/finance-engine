"""Unit tests for `src.outcomes.store.OutcomeStore`."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from src.db.models import ActionType
from src.outcomes.models import DecisionOutcome, OutcomeMetric, OutcomeWindow
from src.outcomes.store import OutcomeStore


def _make_outcome(
    ticker: str,
    ts: datetime,
    *,
    target_d30: date | None = None,
    evaluated_d30: bool = False,
) -> DecisionOutcome:
    """Build a 3-window skeleton; D30 optionally pre-evaluated."""
    base = ts.date()
    target_d30 = target_d30 or (base + timedelta(days=30))
    windows: dict[OutcomeWindow, OutcomeMetric] = {
        OutcomeWindow.D30: OutcomeMetric(
            window=OutcomeWindow.D30,
            target_date=target_d30,
            hit_threshold_used=0.0,
            evaluated_at=datetime(2026, 6, 1, tzinfo=UTC) if evaluated_d30 else None,
            price_at_target=Decimal("105") if evaluated_d30 else None,
            return_pct=0.05 if evaluated_d30 else None,
            spy_return_pct=0.01 if evaluated_d30 else None,
            alpha_pct=0.04 if evaluated_d30 else None,
            hit=True if evaluated_d30 else None,
        ),
        OutcomeWindow.D60: OutcomeMetric(
            window=OutcomeWindow.D60,
            target_date=base + timedelta(days=60),
            hit_threshold_used=0.0,
        ),
        OutcomeWindow.D90: OutcomeMetric(
            window=OutcomeWindow.D90,
            target_date=base + timedelta(days=90),
            hit_threshold_used=0.0,
        ),
    }
    return DecisionOutcome(
        ticker=ticker,
        decision_timestamp=ts,
        entry_price=Decimal("100"),
        action_at_decision=ActionType.BUY,
        pre_overlay_action=ActionType.BUY,
        windows=windows,
    )


@pytest.mark.asyncio
async def test_upsert_creates_file_then_appends_and_replaces(tmp_path: Path) -> None:
    store = OutcomeStore(tmp_path)
    ts_a = datetime(2026, 4, 1, 12, tzinfo=UTC)
    ts_b = datetime(2026, 4, 2, 12, tzinfo=UTC)

    await store.upsert(_make_outcome("MSFT", ts_a))
    await store.upsert(_make_outcome("MSFT", ts_b))

    rows = await store.list_for_ticker("MSFT")
    assert len(rows) == 2
    assert {r.decision_timestamp for r in rows} == {ts_a, ts_b}

    # Replace ts_a in place (now with D30 evaluated).
    replacement = _make_outcome("MSFT", ts_a, evaluated_d30=True)
    await store.upsert(replacement)

    rows_after = await store.list_for_ticker("MSFT")
    assert len(rows_after) == 2  # still 2 — not 3
    by_ts = {r.decision_timestamp: r for r in rows_after}
    assert by_ts[ts_a].windows[OutcomeWindow.D30].evaluated_at is not None
    assert by_ts[ts_b].windows[OutcomeWindow.D30].evaluated_at is None


@pytest.mark.asyncio
async def test_get_returns_none_when_missing(tmp_path: Path) -> None:
    store = OutcomeStore(tmp_path)
    ts = datetime(2026, 4, 1, tzinfo=UTC)
    assert await store.get("MSFT", ts) is None
    await store.upsert(_make_outcome("MSFT", ts))
    got = await store.get("MSFT", ts)
    assert got is not None
    assert got.ticker == "MSFT"


@pytest.mark.asyncio
async def test_list_incomplete_returns_only_matured_unevaluated(tmp_path: Path) -> None:
    store = OutcomeStore(tmp_path)
    now = datetime(2026, 6, 1, 12, tzinfo=UTC)

    # Decision 1: 95 days old → all 3 windows matured.
    ts_old = now - timedelta(days=95)
    await store.upsert(_make_outcome("MSFT", ts_old))

    # Decision 2: 35 days old → only D30 matured (D60, D90 still in future).
    ts_mid = now - timedelta(days=35)
    await store.upsert(_make_outcome("MSFT", ts_mid))

    # Decision 3: 5 days old → nothing matured.
    ts_new = now - timedelta(days=5)
    await store.upsert(_make_outcome("MSFT", ts_new))

    incomplete = await store.list_incomplete(now)
    by_ts: dict[datetime, set[OutcomeWindow]] = {}
    for ticker, ts, window in incomplete:
        assert ticker == "MSFT"
        by_ts.setdefault(ts, set()).add(window)

    assert by_ts[ts_old] == {OutcomeWindow.D30, OutcomeWindow.D60, OutcomeWindow.D90}
    assert by_ts[ts_mid] == {OutcomeWindow.D30}
    assert ts_new not in by_ts  # no windows matured yet


@pytest.mark.asyncio
async def test_list_incomplete_skips_already_evaluated(tmp_path: Path) -> None:
    store = OutcomeStore(tmp_path)
    now = datetime(2026, 6, 1, 12, tzinfo=UTC)
    ts = now - timedelta(days=95)
    await store.upsert(_make_outcome("NVDA", ts, evaluated_d30=True))

    incomplete = await store.list_incomplete(now)
    windows_for_nvda = {w for t, _, w in incomplete if t == "NVDA"}
    assert OutcomeWindow.D30 not in windows_for_nvda  # already evaluated
    assert OutcomeWindow.D60 in windows_for_nvda
    assert OutcomeWindow.D90 in windows_for_nvda


@pytest.mark.asyncio
async def test_list_incomplete_skips_complete_outcomes(tmp_path: Path) -> None:
    """is_complete=True short-circuits scanning the windows dict."""
    store = OutcomeStore(tmp_path)
    now = datetime(2026, 6, 1, 12, tzinfo=UTC)
    ts = now - timedelta(days=120)
    outcome = _make_outcome("MSFT", ts)
    # Mark as complete (even though windows are technically pending).
    outcome = outcome.model_copy(update={"is_complete": True, "final_state": "evaluated"})
    await store.upsert(outcome)

    incomplete = await store.list_incomplete(now)
    assert not any(t == "MSFT" for t, _, _ in incomplete)


@pytest.mark.asyncio
async def test_concurrent_upserts_do_not_corrupt_file(tmp_path: Path) -> None:
    """Multiple concurrent upserts to the same ticker must serialize via filelock."""
    store = OutcomeStore(tmp_path)
    base_ts = datetime(2026, 4, 1, tzinfo=UTC)

    async def _upsert_one(i: int) -> None:
        await store.upsert(_make_outcome("MSFT", base_ts + timedelta(hours=i)))

    await asyncio.gather(*[_upsert_one(i) for i in range(20)])

    rows = await store.list_for_ticker("MSFT")
    # All 20 distinct timestamps must be present — no lost writes.
    assert len({r.decision_timestamp for r in rows}) == 20
