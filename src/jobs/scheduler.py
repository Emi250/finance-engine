"""APScheduler entry point — registers the cron-driven watchlist run.

Wired so that `python -m src.jobs.scheduler` starts a long-running event
loop that fires the watchlist job per the cron expression in settings.

The job itself lives in `src/jobs/watchlist.py`. This module is only
responsible for the cron registration and the singleton scheduler
lifecycle.
"""

from __future__ import annotations

import asyncio
import signal
from typing import Any

import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from src.config import settings
from src.db.session import AsyncSessionLocal
from src.jobs.watchlist import scheduled_watchlist_run

logger = structlog.get_logger(__name__)

_scheduler: AsyncIOScheduler | None = None

# Outcome evaluation runs daily after the NY close so every window-target
# date is reachable as soon as Yahoo publishes the day's close.
OUTCOME_JOB_HOUR_UTC = 23
OUTCOME_JOB_MINUTE_UTC = 30


async def _run_watchlist_job() -> None:
    """APScheduler job target — fire one watchlist run, swallow nothing."""
    summary = await scheduled_watchlist_run(AsyncSessionLocal)
    logger.info(
        "scheduler_tick_done", **{k: v for k, v in summary.to_dict().items() if k != "outcomes"}
    )


async def _run_outcome_evaluation_job() -> None:
    """APScheduler job target — fire one outcome cycle."""
    # Imported lazily so a stripped-down `python -m src.jobs.scheduler` boot
    # doesn't blow up if `src.outcomes.*` ever picks up a heavy dep.
    from src.api.dependencies import get_outcome_evaluator

    evaluator = get_outcome_evaluator()
    report = await evaluator.run_evaluation_cycle()
    logger.info(
        "outcome_job_done",
        evaluated=report.evaluated_count,
        pending=report.pending_count,
        abandoned=report.abandoned_count,
        errors=len(report.errors),
    )


def build_scheduler() -> AsyncIOScheduler:
    """Construct + return the AsyncIOScheduler with all cron jobs registered."""
    sched = AsyncIOScheduler(timezone=settings.watchlist_cron_timezone)
    trigger = CronTrigger(
        day_of_week=settings.watchlist_cron_day_of_week,
        hour=settings.watchlist_cron_hour,
        minute=settings.watchlist_cron_minute,
        timezone=settings.watchlist_cron_timezone,
    )
    sched.add_job(
        _run_watchlist_job,
        trigger=trigger,
        id="watchlist_run",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
    )
    outcome_trigger = CronTrigger(
        hour=OUTCOME_JOB_HOUR_UTC,
        minute=OUTCOME_JOB_MINUTE_UTC,
        timezone="UTC",
    )
    sched.add_job(
        _run_outcome_evaluation_job,
        trigger=outcome_trigger,
        id="outcome_evaluation_run",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
    )
    return sched


def get_scheduler() -> AsyncIOScheduler:
    """Process-wide singleton."""
    global _scheduler
    if _scheduler is None:
        _scheduler = build_scheduler()
    return _scheduler


async def _main() -> None:
    sched = get_scheduler()
    sched.start()
    logger.info(
        "scheduler_started",
        cron_day_of_week=settings.watchlist_cron_day_of_week,
        cron_hour=settings.watchlist_cron_hour,
        cron_minute=settings.watchlist_cron_minute,
        cron_timezone=settings.watchlist_cron_timezone,
    )

    stop_event = asyncio.Event()

    def _signal_handler(*_args: Any) -> None:
        logger.info("scheduler_shutdown_signal")
        stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:  # pragma: no cover — Windows
            signal.signal(sig, _signal_handler)

    await stop_event.wait()
    sched.shutdown(wait=True)


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(_main())


__all__ = ["build_scheduler", "get_scheduler"]
