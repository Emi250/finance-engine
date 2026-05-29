"""Scheduled watchlist run — the workhorse of the alerts pipeline.

Per cron tick: for each ticker in `settings.watchlist`,
    1. compute the deterministic decision (SOURCE=SCHEDULED, persisted),
    2. optionally synthesize the Gemini reasoning (best-effort),
    3. enqueue any triggered alerts via the dispatcher,
then drain PENDING alerts via the Telegram worker once at the end.

Failures per ticker are logged and DO NOT abort the rest of the loop —
one flaky upstream shouldn't suppress the whole batch.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial

import structlog
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.ai.decision_advisor import generate_timing_plan, synthesize_full_decision
from src.alerts.dispatcher import evaluate_and_enqueue_alerts
from src.alerts.telegram_client import TelegramClient
from src.alerts.worker import ProcessSummary, process_pending_alerts
from src.api.dependencies import (
    get_fred_source,
    get_google_trends_source,
    get_openinsider_source,
    get_sec_edgar_source,
    get_yfinance_source,
)
from src.config import settings
from src.db.models import Decision as DBDecision
from src.db.models import DecisionSource
from src.scoring.decision_engine import compute_decision

logger = structlog.get_logger(__name__)


@dataclass
class TickerOutcome:
    ticker: str
    ok: bool
    error: str | None = None
    decision_action: str | None = None
    total_score: float | None = None
    alerts_enqueued: int = 0


@dataclass
class RunSummary:
    started_at: datetime
    finished_at: datetime | None = None
    duration_seconds: float | None = None
    tickers_processed: int = 0
    tickers_failed: int = 0
    decisions_created: int = 0
    alerts_enqueued: int = 0
    alerts_sent: int = 0
    alerts_failed: int = 0
    alerts_skipped_no_config: int = 0
    outcomes: list[TickerOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "duration_seconds": self.duration_seconds,
            "tickers_processed": self.tickers_processed,
            "tickers_failed": self.tickers_failed,
            "decisions_created": self.decisions_created,
            "alerts_enqueued": self.alerts_enqueued,
            "alerts_sent": self.alerts_sent,
            "alerts_failed": self.alerts_failed,
            "alerts_skipped_no_config": self.alerts_skipped_no_config,
            "outcomes": [
                {
                    "ticker": o.ticker,
                    "ok": o.ok,
                    "error": o.error,
                    "decision_action": o.decision_action,
                    "total_score": o.total_score,
                    "alerts_enqueued": o.alerts_enqueued,
                }
                for o in self.outcomes
            ],
        }


async def _process_one_ticker(
    session: AsyncSession,
    ticker: str,
    *,
    with_synthesis: bool,
    dedup_window_hours: int,
) -> TickerOutcome:
    log = logger.bind(component="watchlist_job", ticker=ticker)
    fred = get_fred_source()
    yfin = get_yfinance_source()
    openinsider = get_openinsider_source()
    google_trends = get_google_trends_source()
    sec_edgar = get_sec_edgar_source()

    # Attach a timing plan (SPEC §9 Mode 2) only when synthesis is enabled —
    # both are AI steps and the scheduled run wants them together. The advisor
    # runs inside `compute_decision`, so the persisted snapshot carries the plan.
    timing_advisor = (
        partial(generate_timing_plan, watchlist={t.upper() for t in settings.watchlist})
        if with_synthesis
        else None
    )

    try:
        decision, raw_signals, delta = await compute_decision(
            ticker,
            fred=fred,
            yfin=yfin,
            openinsider=openinsider,
            google_trends=google_trends,
            sec_edgar=sec_edgar,
            db=session,
            persist=True,
            source=DecisionSource.SCHEDULED,
            timing_advisor=timing_advisor,
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("watchlist_ticker_failed", error=str(exc)[:500])
        return TickerOutcome(ticker=ticker, ok=False, error=f"{type(exc).__name__}: {exc!s}"[:500])

    if with_synthesis:
        try:
            decision.reasoning_md = await synthesize_full_decision(decision, raw_signals)
        except Exception as exc:  # noqa: BLE001 — best-effort, never blocks alerts
            log.warning(
                "watchlist_synthesis_failed",
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )

    # The freshly-persisted row's id is what we need to attach alerts to.
    # `compute_decision` doesn't return it, so re-resolve via the snapshot
    # query (latest SCHEDULED row for this ticker — which is the one we
    # just wrote).
    stmt = (
        select(DBDecision.id)
        .where(DBDecision.ticker == ticker)
        .where(DBDecision.source == DecisionSource.SCHEDULED)
        .order_by(desc(DBDecision.created_at))
        .limit(1)
    )
    decision_id = (await session.execute(stmt)).scalar_one()

    enqueued = await evaluate_and_enqueue_alerts(
        session,
        decision=decision,
        delta=delta,
        decision_id=decision_id,
        dedup_window_hours=dedup_window_hours,
    )

    return TickerOutcome(
        ticker=ticker,
        ok=True,
        decision_action=decision.action.value,
        total_score=decision.total_score,
        alerts_enqueued=len(enqueued),
    )


async def scheduled_watchlist_run(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    telegram_client: TelegramClient | None = None,
    tickers: list[str] | None = None,
    with_synthesis: bool = True,
    dedup_window_hours: int | None = None,
    process_callback: Callable[[AsyncSession, TelegramClient], Awaitable[ProcessSummary]]
    | None = None,
) -> RunSummary:
    """Execute one watchlist cycle and return the run summary.

    `session_factory` is dependency-injected so tests can pass an in-memory
    SQLite factory. `tickers` defaults to `settings.watchlist`.
    `telegram_client` defaults to a fresh `TelegramClient()` reading the
    env-configured token/chat_id.
    """
    summary = RunSummary(started_at=datetime.now(UTC))
    tick_list = tickers or settings.watchlist
    window = (
        dedup_window_hours if dedup_window_hours is not None else settings.alerts_dedup_window_hours
    )
    client = telegram_client or TelegramClient()
    start = time.perf_counter()

    for ticker in tick_list:
        async with session_factory() as session:
            outcome = await _process_one_ticker(
                session,
                ticker,
                with_synthesis=with_synthesis,
                dedup_window_hours=window,
            )
        summary.outcomes.append(outcome)
        if outcome.ok:
            summary.tickers_processed += 1
            summary.decisions_created += 1
            summary.alerts_enqueued += outcome.alerts_enqueued
        else:
            summary.tickers_failed += 1

    async with session_factory() as session:
        process_fn = process_callback or process_pending_alerts
        process_summary = await process_fn(session, client)

    summary.alerts_sent = process_summary.sent
    summary.alerts_failed = process_summary.failed
    summary.alerts_skipped_no_config = process_summary.skipped_no_config
    summary.finished_at = datetime.now(UTC)
    summary.duration_seconds = round(time.perf_counter() - start, 3)

    logger.info(
        "watchlist_run_done",
        tickers_processed=summary.tickers_processed,
        tickers_failed=summary.tickers_failed,
        alerts_enqueued=summary.alerts_enqueued,
        alerts_sent=summary.alerts_sent,
        alerts_failed=summary.alerts_failed,
        alerts_skipped_no_config=summary.alerts_skipped_no_config,
        duration_seconds=summary.duration_seconds,
    )
    return summary


__all__ = ["RunSummary", "TickerOutcome", "scheduled_watchlist_run"]
