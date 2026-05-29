"""HTTP surface for the alerts pipeline.

Endpoints:
- `GET /alerts` — paginated listing, optional ticker/status filters.
- `POST /alerts/test` — round-trip ping to verify Telegram credentials.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.alerts.telegram_client import TelegramClient
from src.db.models import Alert as DBAlert
from src.db.models import AlertSeverity, AlertStatus, AlertType
from src.db.session import get_session

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/alerts", tags=["alerts"])


class AlertOut(BaseModel):
    id: int
    ticker: str
    decision_id: int
    alert_type: AlertType
    severity: AlertSeverity
    status: AlertStatus
    payload: dict[str, Any]
    telegram_message_id: int | None
    created_at: datetime
    sent_at: datetime | None
    error: str | None

    @classmethod
    def from_row(cls, row: DBAlert) -> AlertOut:
        return cls(
            id=row.id,
            ticker=row.ticker,
            decision_id=row.decision_id,
            alert_type=row.alert_type,
            severity=row.severity,
            status=row.status,
            payload=row.payload or {},
            telegram_message_id=row.telegram_message_id,
            created_at=row.created_at,
            sent_at=row.sent_at,
            error=row.error,
        )


class TestAlertResponse(BaseModel):
    telegram_message_id: int | None
    chat_id: str
    text_preview: str


@router.get(
    "",
    response_model=list[AlertOut],
    summary="List recent alerts (most recent first)",
)
async def list_alerts(
    db: Annotated[AsyncSession, Depends(get_session)],
    ticker: Annotated[str | None, Query(description="Filter by ticker.")] = None,
    alert_status: Annotated[
        AlertStatus | None,
        Query(alias="status", description="Filter by alert status."),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200, description="Cap at 200.")] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[AlertOut]:
    stmt = select(DBAlert)
    if ticker:
        stmt = stmt.where(DBAlert.ticker == ticker.upper())
    if alert_status is not None:
        stmt = stmt.where(DBAlert.status == alert_status)
    stmt = stmt.order_by(desc(DBAlert.created_at)).offset(offset).limit(limit)
    rows = (await db.execute(stmt)).scalars().all()
    return [AlertOut.from_row(r) for r in rows]


@router.post(
    "/test",
    response_model=TestAlertResponse,
    summary="Send a test message to verify Telegram setup",
)
async def send_test_alert() -> TestAlertResponse:
    """Roundtrip a plain message to the configured chat.

    Bypasses the DB — the message is not persisted as an Alert row, since
    it carries no decision context. Useful as a smoke check after editing
    `.env`.
    """
    client = TelegramClient()
    if not client.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Telegram is not configured: set TELEGRAM_BOT_TOKEN and "
                "TELEGRAM_CHAT_ID in the environment."
            ),
        )

    from src.alerts.templates import escape_markdown_v2

    text = escape_markdown_v2("Investment Engine — test alert. OK.")
    try:
        bot = await client._bot_handle()  # noqa: SLF001 — intentional reuse
        message = await bot.send_message(  # type: ignore[attr-defined]
            chat_id=client._chat_id,
            text=text,
            parse_mode="MarkdownV2",
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("telegram_test_failed", error=str(exc)[:500])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"telegram send failed: {type(exc).__name__}: {exc!s}"[:500],
        ) from exc

    message_id = int(getattr(message, "message_id", 0)) or None
    return TestAlertResponse(
        telegram_message_id=message_id,
        chat_id=client._chat_id,
        text_preview=text[:200],
    )


__all__ = ["router"]
