"""Unit tests for `src.jobs.watchlist.scheduled_watchlist_run`.

The watchlist module imports the source singletons (fred, yfin, etc.) at
module level. Tests monkeypatch `compute_decision` directly so the real
sources never get called — the focus is on the orchestration: per-ticker
failure isolation, source-tag persistence, and worker ordering.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.ext.asyncio import (
    AsyncSession as _AsyncSession,
)
from src.alerts.telegram_client import TelegramClient
from src.alerts.worker import ProcessSummary
from src.db.models import (
    ActionType as DBActionType,
)
from src.db.models import (
    Alert as DBAlert,
)
from src.db.models import (
    AlertSeverity,
    AlertStatus,
    AlertType,
    Base,
    DecisionSource,
)
from src.db.models import (
    Decision as DBDecision,
)
from src.decisions.delta import _build_no_previous_delta
from src.jobs import watchlist as watchlist_mod
from src.scoring.base import ActionType, Decision, LayerScore, PillarScore

NOW = datetime(2026, 5, 28, 12, 0, tzinfo=UTC)


@pytest.fixture
async def session_factory() -> async_sessionmaker[_AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(bind=engine, expire_on_commit=False)


def _decision(ticker: str, action: ActionType = ActionType.ACCUMULATE) -> Decision:
    pillar = PillarScore(pillar="smart_money", score=0.5, weight=0.3, signals=[])
    layer = LayerScore(layer="selection", score=0.5, weight=0.5, pillars=[pillar], computed_at=NOW)
    return Decision(
        ticker=ticker,
        timestamp=NOW,
        total_score=0.6,
        action=action,
        position_size_pct=5.0,
        layers=[layer],
        reasoning_md="",
        timing_plan=None,
        confidence=0.7,
        risk_overrides=[],
        claude_overrides=[],
    )


def _patch_compute_decision(
    monkeypatch: pytest.MonkeyPatch, *, fail_for: set[str] | None = None
) -> None:
    """Stub `compute_decision` to write a SCHEDULED row + return a no-prev delta."""

    async def _fake_compute(
        ticker: str,
        *,
        db: AsyncSession,
        persist: bool,
        source: DecisionSource = DecisionSource.ON_DEMAND,
        **_: Any,
    ) -> tuple[Decision, dict[str, Any], Any]:
        if fail_for and ticker in fail_for:
            raise RuntimeError(f"upstream blew up for {ticker}")
        decision = _decision(ticker)
        row = DBDecision(
            ticker=ticker,
            date=NOW.date(),
            total_score=decision.total_score,
            action=DBActionType(decision.action.value),
            position_size=decision.position_size_pct,
            source=source,
        )
        db.add(row)
        await db.flush()
        await db.commit()
        delta = _build_no_previous_delta(ticker, decision.total_score, decision.action)
        return decision, {}, delta

    monkeypatch.setattr(watchlist_mod, "compute_decision", _fake_compute)

    # Skip synthesis entirely so the job doesn't try to hit Gemini.
    async def _no_synthesis(*_a: Any, **_kw: Any) -> str:
        return ""

    monkeypatch.setattr(watchlist_mod, "synthesize_full_decision", _no_synthesis)


@pytest.mark.asyncio
async def test_watchlist_run_all_ok(
    session_factory: async_sessionmaker[_AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compute_decision(monkeypatch)
    process = AsyncMock(return_value=ProcessSummary(pending_seen=0, sent=0))

    client = TelegramClient(token="", chat_id="")  # unconfigured — won't matter

    summary = await watchlist_mod.scheduled_watchlist_run(
        session_factory,
        telegram_client=client,
        tickers=["MSFT", "TSM", "NVDA"],
        with_synthesis=False,
        process_callback=process,
    )

    assert summary.tickers_processed == 3
    assert summary.tickers_failed == 0
    assert summary.decisions_created == 3


@pytest.mark.asyncio
async def test_watchlist_run_one_failure_others_succeed(
    session_factory: async_sessionmaker[_AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compute_decision(monkeypatch, fail_for={"TSM"})
    process = AsyncMock(return_value=ProcessSummary(pending_seen=0, sent=0))
    client = TelegramClient(token="", chat_id="")

    summary = await watchlist_mod.scheduled_watchlist_run(
        session_factory,
        telegram_client=client,
        tickers=["MSFT", "TSM", "NVDA"],
        with_synthesis=False,
        process_callback=process,
    )

    assert summary.tickers_processed == 2
    assert summary.tickers_failed == 1
    failed = [o for o in summary.outcomes if not o.ok]
    assert failed[0].ticker == "TSM"
    assert "blew up" in (failed[0].error or "")


@pytest.mark.asyncio
async def test_watchlist_run_persists_source_scheduled(
    session_factory: async_sessionmaker[_AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compute_decision(monkeypatch)
    process = AsyncMock(return_value=ProcessSummary())
    client = TelegramClient(token="", chat_id="")

    await watchlist_mod.scheduled_watchlist_run(
        session_factory,
        telegram_client=client,
        tickers=["MSFT"],
        with_synthesis=False,
        process_callback=process,
    )

    async with session_factory() as session:
        rows = (await session.execute(select(DBDecision))).scalars().all()
        assert len(rows) == 1
        assert rows[0].source == DecisionSource.SCHEDULED


@pytest.mark.asyncio
async def test_pending_alerts_processed_in_severity_order(
    session_factory: async_sessionmaker[_AsyncSession],
) -> None:
    """Worker fetches PENDING alerts sorted by severity DESC."""
    # Plant a decision and three PENDING alerts of mixed severity.
    async with session_factory() as session:
        deci = DBDecision(
            ticker="MSFT",
            date=NOW.date(),
            total_score=0.0,
            action=DBActionType.HOLD,
            position_size=0.0,
        )
        session.add(deci)
        await session.flush()
        for sev, atype in [
            (AlertSeverity.NORMAL, AlertType.ACTION_THRESHOLD_CROSSED),
            (AlertSeverity.CRITICAL, AlertType.STOP_LOSS_TRIGGERED),
            (AlertSeverity.HIGH, AlertType.NEW_STRONG_SIGNAL),
        ]:
            session.add(
                DBAlert(
                    ticker="MSFT",
                    decision_id=deci.id,
                    alert_type=atype,
                    severity=sev,
                    payload={},
                    status=AlertStatus.PENDING,
                )
            )
        await session.commit()

    seen_order: list[AlertSeverity] = []

    class _FakeClient:
        @property
        def is_configured(self) -> bool:
            return True

        async def send_alert(self, alert: DBAlert) -> Any:
            seen_order.append(alert.severity)
            from src.alerts.telegram_client import SendResult

            return SendResult(status=AlertStatus.SENT, telegram_message_id=1, sent_at=NOW)

    from src.alerts.worker import process_pending_alerts

    async with session_factory() as session:
        summary = await process_pending_alerts(session, _FakeClient())  # type: ignore[arg-type]

    assert summary.pending_seen == 3
    assert summary.sent == 3
    assert seen_order == [AlertSeverity.CRITICAL, AlertSeverity.HIGH, AlertSeverity.NORMAL]
