"""Alerts package — trigger detection + Telegram dispatch (SPEC §13).

Layered:
- `dispatcher` — pure logic: delta + risk_overrides → list[Alert] (PENDING).
- `templates` — MarkdownV2 templates, one per alert_type.
- `telegram_client` — async wrapper around python-telegram-bot, with retry.
- `worker` — drains PENDING alerts and sends via the configured client.
"""

from src.alerts.dispatcher import evaluate_and_enqueue_alerts
from src.alerts.telegram_client import SendResult, TelegramClient
from src.alerts.worker import ProcessSummary, process_pending_alerts

__all__ = [
    "ProcessSummary",
    "SendResult",
    "TelegramClient",
    "evaluate_and_enqueue_alerts",
    "process_pending_alerts",
]
