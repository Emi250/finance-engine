"""Async Telegram dispatcher with bounded retry.

Wraps `python-telegram-bot` so the rest of the codebase only sees a thin
`send_alert` coroutine returning a structured `SendResult`. Retries up to
3 attempts on transient errors (network, 429, 5xx) with backoff. Non-
retryable errors (400/401) fail fast — typically a malformed message or
bad credentials, and re-sending only makes it worse.

`is_configured=False` makes `send_alert` a no-op that returns
`SKIPPED_NO_CONFIG`. This is the path the watchlist job takes before the
user has wired up their bot credentials — the alerts pipeline still runs
and the audit trail still gets populated; only the network leg is muted.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime

import structlog

from src.config import settings
from src.db.models import Alert as DBAlert
from src.db.models import AlertStatus

logger = structlog.get_logger(__name__)

_BACKOFFS_SECONDS: tuple[float, ...] = (2.0, 8.0, 30.0)


@dataclass(frozen=True)
class SendResult:
    """Outcome of one `TelegramClient.send_alert` call."""

    status: AlertStatus
    telegram_message_id: int | None = None
    error: str | None = None
    sent_at: datetime | None = None


_NON_RETRYABLE = {"BadRequest", "Forbidden", "Unauthorized", "InvalidToken"}


def _is_retryable(exc: BaseException) -> bool:
    """True for 429s, 5xx, and network-class failures; False for 400/401.

    Unknown errors default to retryable so transient classes we haven't
    seen don't fail permanently after one attempt.
    """
    return type(exc).__name__ not in _NON_RETRYABLE


class TelegramClient:
    """Thin async wrapper over python-telegram-bot.

    Lazy bot construction: `python-telegram-bot` is only imported on the
    first send. This keeps the dispatcher importable in tests / CI runs
    where the dependency might not be relevant.
    """

    def __init__(
        self,
        token: str | None = None,
        chat_id: str | None = None,
    ) -> None:
        token = token if token is not None else settings.telegram_bot_token.get_secret_value()
        chat_id = chat_id if chat_id is not None else settings.telegram_chat_id
        self._token: str = token or ""
        self._chat_id: str = chat_id or ""
        self._bot: object | None = None  # late-bound

    @property
    def is_configured(self) -> bool:
        return bool(self._token) and bool(self._chat_id)

    async def _bot_handle(self) -> object:
        if self._bot is None:
            from telegram import Bot

            self._bot = Bot(token=self._token)
        return self._bot

    async def send_alert(self, alert: DBAlert) -> SendResult:
        from src.alerts.templates import render_alert

        if not self.is_configured:
            logger.warning(
                "telegram_skipped_no_config",
                alert_id=alert.id,
                ticker=alert.ticker,
                alert_type=alert.alert_type.value,
            )
            return SendResult(status=AlertStatus.SKIPPED_NO_CONFIG, error="telegram_not_configured")

        text = render_alert(alert)
        last_error: BaseException | None = None
        bot = await self._bot_handle()

        for attempt, backoff in enumerate((0.0,) + _BACKOFFS_SECONDS):
            if backoff > 0:
                await asyncio.sleep(backoff)
            try:
                message = await bot.send_message(  # type: ignore[attr-defined]
                    chat_id=self._chat_id,
                    text=text,
                    parse_mode="MarkdownV2",
                )
                message_id = int(getattr(message, "message_id", 0)) or None
                logger.info(
                    "telegram_sent",
                    alert_id=alert.id,
                    ticker=alert.ticker,
                    alert_type=alert.alert_type.value,
                    telegram_message_id=message_id,
                    attempts=attempt + 1,
                )
                return SendResult(
                    status=AlertStatus.SENT,
                    telegram_message_id=message_id,
                    sent_at=datetime.now(UTC),
                )
            except Exception as exc:  # noqa: BLE001 — classify, do not propagate
                last_error = exc
                if not _is_retryable(exc) or attempt == len(_BACKOFFS_SECONDS):
                    break
                logger.warning(
                    "telegram_retrying",
                    alert_id=alert.id,
                    attempt=attempt + 1,
                    error_type=type(exc).__name__,
                    error=str(exc)[:200],
                )

        err_text = f"{type(last_error).__name__}: {str(last_error)[:500]}" if last_error else None
        logger.error(
            "telegram_failed",
            alert_id=alert.id,
            ticker=alert.ticker,
            alert_type=alert.alert_type.value,
            error=err_text,
        )
        return SendResult(status=AlertStatus.FAILED, error=err_text)


__all__ = ["SendResult", "TelegramClient"]
