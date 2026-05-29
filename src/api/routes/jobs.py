"""Manual triggers for background jobs (SPEC §13)."""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter

from src.db.session import AsyncSessionLocal
from src.jobs.watchlist import scheduled_watchlist_run

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post(
    "/watchlist_run",
    summary="Fire one watchlist run immediately (synchronous).",
)
async def trigger_watchlist_run() -> dict[str, Any]:
    """Run the watchlist job once and return its `RunSummary` as JSON.

    Synchronous — blocks until the cycle finishes. Useful for manual
    re-runs after editing `.env`, and as the test surface for the
    pipeline (no need to wait for the cron tick).
    """
    summary = await scheduled_watchlist_run(AsyncSessionLocal)
    return summary.to_dict()


__all__ = ["router"]
