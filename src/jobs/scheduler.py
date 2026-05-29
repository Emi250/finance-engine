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


async def _run_watchlist_job() -> None:
    """APScheduler job target — fire one watchlist run, swallow nothing."""
    summary = await scheduled_watchlist_run(AsyncSessionLocal)
    logger.info(
        "scheduler_tick_done", **{k: v for k, v in summary.to_dict().items() if k != "outcomes"}
    )


def build_scheduler() -> AsyncIOScheduler:
    """Construct + return the AsyncIOScheduler with the cron job registered."""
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
