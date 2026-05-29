"""Unit tests for the Telegram client and templates.

The `telegram` package is stubbed via monkeypatching `Bot` on the
telegram_client module — we never instantiate a real network connection.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from src.alerts import templates
from src.alerts.telegram_client import TelegramClient
from src.db.models import Alert as DBAlert
from src.db.models import AlertSeverity, AlertStatus, AlertType

NOW = datetime(2026, 5, 28, 12, 0, tzinfo=UTC)


def _alert(alert_type: AlertType, payload: dict[str, object] | None = None) -> DBAlert:
    row = DBAlert(
        id=1,
        ticker="MSFT",
        decision_id=1,
        alert_type=alert_type,
        severity=AlertSeverity.HIGH,
        payload=payload or {"action": "BUY", "total_score": 1.0},
        status=AlertStatus.PENDING,
    )
    row.created_at = NOW
    return row


@pytest.fixture
def _patch_bot(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stub `telegram.Bot` for any test that exercises the network leg."""
    fake_message = MagicMock(message_id=123456)
    fake_bot = MagicMock()
    fake_bot.send_message = AsyncMock(return_value=fake_message)

    class _FakeBotCtor:
        def __init__(self, token: str) -> None:
            self.token = token

        def __new__(cls, token: str) -> object:  # type: ignore[misc]
            return fake_bot

    # The client imports `Bot` lazily inside `_bot_handle`; patch on import path.
    import sys
    import types

    fake_telegram = types.ModuleType("telegram")
    fake_telegram.Bot = _FakeBotCtor  # type: ignore[attr-defined]

    class _ErrorPkg:
        class RetryAfter(Exception):
            pass

        class TimedOut(Exception):
            pass

        class NetworkError(Exception):
            pass

        class BadRequest(Exception):
            pass

        class Forbidden(Exception):
            pass

    fake_telegram.error = _ErrorPkg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "telegram", fake_telegram)
    return fake_bot


@pytest.mark.asyncio
async def test_unconfigured_client_returns_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TelegramClient(token="", chat_id="")
    assert client.is_configured is False
    result = await client.send_alert(_alert(AlertType.NEW_STRONG_SIGNAL))
    assert result.status == AlertStatus.SKIPPED_NO_CONFIG
    assert result.telegram_message_id is None


@pytest.mark.asyncio
async def test_send_success_captures_message_id(_patch_bot: MagicMock) -> None:
    client = TelegramClient(token="tok", chat_id="chat")
    result = await client.send_alert(_alert(AlertType.NEW_STRONG_SIGNAL))
    assert result.status == AlertStatus.SENT
    assert result.telegram_message_id == 123456
    _patch_bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_send_429_retries_and_eventually_succeeds(
    _patch_bot: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    retry_exc = sys.modules["telegram"].error.RetryAfter("rate limited")  # type: ignore[attr-defined]
    fake_message = MagicMock(message_id=999)
    _patch_bot.send_message = AsyncMock(side_effect=[retry_exc, retry_exc, fake_message])

    # Skip the real sleep delays.
    async def _no_sleep(_t: float) -> None:
        return None

    monkeypatch.setattr("src.alerts.telegram_client.asyncio.sleep", _no_sleep)

    client = TelegramClient(token="tok", chat_id="chat")
    result = await client.send_alert(_alert(AlertType.NEW_STRONG_SIGNAL))
    assert result.status == AlertStatus.SENT
    assert result.telegram_message_id == 999
    assert _patch_bot.send_message.await_count == 3


@pytest.mark.asyncio
async def test_send_400_does_not_retry(
    _patch_bot: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    bad = sys.modules["telegram"].error.BadRequest("malformed")  # type: ignore[attr-defined]
    _patch_bot.send_message = AsyncMock(side_effect=bad)

    async def _no_sleep(_t: float) -> None:
        return None

    monkeypatch.setattr("src.alerts.telegram_client.asyncio.sleep", _no_sleep)

    client = TelegramClient(token="tok", chat_id="chat")
    result = await client.send_alert(_alert(AlertType.NEW_STRONG_SIGNAL))
    assert result.status == AlertStatus.FAILED
    assert "BadRequest" in (result.error or "")
    # Exactly 1 attempt — no retry.
    assert _patch_bot.send_message.await_count == 1


def test_markdown_v2_escapes_special_chars() -> None:
    raw = "Score 0.5_underscore.dot-minus(paren)!"
    out = templates.escape_markdown_v2(raw)
    # Each special char must be preceded by '\\'.
    for ch in "_.-()!":
        assert f"\\{ch}" in out


def test_all_four_renderers_produce_nonempty_strings_with_ticker_and_ts() -> None:
    payloads = {
        AlertType.NEW_STRONG_SIGNAL: {
            "action": "STRONG_BUY",
            "total_score": 1.8,
            "top_3_pillars": [{"pillar": "smart_money", "score": 1.5}],
            "reasoning_excerpt": "Insiders buying.",
        },
        AlertType.SIGNIFICANT_SCORE_CHANGE: {
            "score_previous": 0.5,
            "score_current": 1.5,
            "delta": 1.0,
            "top_2_pillar_movers": [
                {
                    "pillar": "earnings_momentum",
                    "previous": 0.5,
                    "current": 1.5,
                    "delta": 1.0,
                }
            ],
            "days_since_previous": 2.0,
        },
        AlertType.STOP_LOSS_TRIGGERED: {
            "cost_basis": 100.0,
            "current_price": 80.0,
            "loss_pct": -20.0,
            "position_value": 8_000.0,
            "sector": "Technology",
        },
        AlertType.ACTION_THRESHOLD_CROSSED: {
            "action_previous": "HOLD",
            "action_current": "ACCUMULATE",
            "total_score_current": 0.6,
        },
    }
    for alert_type, payload in payloads.items():
        alert = _alert(alert_type, payload=payload)
        text = templates.render_alert(alert)
        assert text  # non-empty
        # Ticker appears (with escaping it's still literal for plain letters).
        assert "MSFT" in text
        # Timestamp footer rendered.
        assert "2026" in text


def test_new_strong_renders_timing_plan_block() -> None:
    """SPEC §13: NEW_STRONG_SIGNAL with a timing plan renders CUÁNDO/STOP/EVENTOS."""
    payload = {
        "action": "BUY",
        "total_score": 1.24,
        "position_size_pct": 7.5,
        "top_3_pillars": [{"pillar": "smart_money", "score": 1.5}],
        "reasoning_excerpt": "Convergencia fuerte.",
        "timing_plan": {
            "timing_advice": "scale_in",
            "entries": [
                {"pct": 50, "trigger": "market_open", "conditions": []},
                {"pct": 50, "trigger": "price<=180", "conditions": []},
            ],
            "stop_loss_price": 165.0,
            "stop_loss_pct": -15.0,
            "no_go_conditions": ["VIX>25", "gap_up>3%"],
            "upcoming_events": ["Earnings 2026-08-27"],
        },
    }
    text = templates.render_alert(_alert(AlertType.NEW_STRONG_SIGNAL, payload=payload))

    assert "CUÁNDO" in text
    # `market_open` is MarkdownV2-escaped (underscore → \_), so match the stem.
    assert "market" in text
    assert "NO COMPRAR SI" in text
    assert "STOP LOSS" in text
    assert "EVENTOS" in text
    assert "Earnings 2026" in text


def test_new_strong_omits_timing_block_when_absent() -> None:
    """No timing_plan in payload → no CUÁNDO block (HOLD/SELL or AI disabled)."""
    payload = {"action": "BUY", "total_score": 1.0, "top_3_pillars": []}
    text = templates.render_alert(_alert(AlertType.NEW_STRONG_SIGNAL, payload=payload))
    assert "CUÁNDO" not in text
