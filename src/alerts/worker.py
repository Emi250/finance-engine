"""Drain PENDING alerts via a TelegramClient.

Single-pass worker (no loop) — the scheduled job calls this once per run.
Orders by severity DESC (CRITICAL first) then by created_at ASC so the
oldest critical alert ships before newer normal ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog
from sqlalchemy import Case, case, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.alerts.telegram_client import TelegramClient
from src.db.models import Alert as DBAlert
from src.db.models import AlertSeverity, AlertStatus

logger = structlog.get_logger(__name__)


@dataclass
class ProcessSummary:
    """How many PENDING alerts the worker drained, broken down by outcome."""

    pending_seen: int = 0
    sent: int = 0
    failed: int = 0
    skipped_no_config: int = 0


def _severity_order_expr() -> Case[int]:
    """Sort PENDING rows so CRITICAL > HIGH > NORMAL within the same query.

    Using `case()` keeps this portable across Postgres and the SQLite test
    backend (which doesn't know about the Postgres ENUM ordering).
    """
    return case(
        (DBAlert.severity == AlertSeverity.CRITICAL, 0),
        (DBAlert.severity == AlertSeverity.HIGH, 1),
        (DBAlert.severity == AlertSeverity.NORMAL, 2),
        else_=3,
    )


async def process_pending_alerts(
    session: AsyncSession,
    client: TelegramClient,
) -> ProcessSummary:
    """Send every PENDING alert via `client`, mutate rows with the outcome."""
    summary = ProcessSummary()
    stmt = (
        select(DBAlert)
        .where(DBAlert.status == AlertStatus.PENDING)
        .order_by(_severity_order_expr(), DBAlert.created_at.asc())
    )
    rows = (await session.execute(stmt)).scalars().all()
    summary.pending_seen = len(rows)

    for row in rows:
        result = await client.send_alert(row)
        row.status = result.status
        row.telegram_message_id = result.telegram_message_id
        row.sent_at = result.sent_at
        row.error = result.error
        if result.status == AlertStatus.SENT:
            summary.sent += 1
        elif result.status == AlertStatus.SKIPPED_NO_CONFIG:
            summary.skipped_no_config += 1
        else:
            summary.failed += 1

    await session.commit()
    logger.info(
        "alerts_process_done",
        pending_seen=summary.pending_seen,
        sent=summary.sent,
        failed=summary.failed,
        skipped_no_config=summary.skipped_no_config,
    )
    return summary


__all__ = ["ProcessSummary", "process_pending_alerts"]
