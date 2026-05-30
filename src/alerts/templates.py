"""MarkdownV2 templates for each alert type.

Telegram's MarkdownV2 requires escaping a fixed set of special chars:
    _ * [ ] ( ) ~ ` > # + - = | { } . !

Every dynamic value passed into the message body MUST go through
`escape_markdown_v2` first, even inside code blocks, or the Bot API
rejects the request with 400.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from src.config import settings
from src.db.models import Alert as DBAlert
from src.db.models import AlertSeverity, AlertType

_MD_SPECIALS = "_*[]()~`>#+-=|{}.!"


def escape_markdown_v2(text: str) -> str:
    """Escape every char Telegram's MarkdownV2 parser treats as syntax."""
    out: list[str] = []
    for ch in text:
        if ch in _MD_SPECIALS:
            out.append("\\")
        out.append(ch)
    return "".join(out)


def _esc(value: Any) -> str:
    return escape_markdown_v2("" if value is None else str(value))


def _fmt_num(value: Any, places: int = 2, signed: bool = False) -> str:
    if value is None:
        return _esc("?")
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return _esc(str(value))
    if signed:
        return escape_markdown_v2(f"{as_float:+.{places}f}")
    return escape_markdown_v2(f"{as_float:.{places}f}")


def _severity_prefix(severity: AlertSeverity) -> str:
    if severity == AlertSeverity.CRITICAL:
        return "\U0001f6a8"  # 🚨
    if severity == AlertSeverity.HIGH:
        return "⚠️"  # ⚠️
    return "ℹ️"  # ℹ️


def _user_timestamp(alert: DBAlert) -> str:
    """Render alert.created_at in the configured TZ, MarkdownV2-escaped."""
    ts: datetime = alert.created_at if alert.created_at is not None else datetime.now()
    try:
        tz = ZoneInfo(settings.timezone)
        local = ts.astimezone(tz)
    except Exception:
        local = ts
    return escape_markdown_v2(local.strftime("%Y-%m-%d %H:%M %Z"))


def _render_timing_plan(plan: dict[str, Any]) -> list[str]:
    """Render the tactical timing block (SPEC §13: CUÁNDO / NO COMPRAR / STOP / EVENTOS).

    Returns a list of MarkdownV2 lines, or empty if the plan is absent. Each
    dynamic value is escaped; the section emojis are literal (not specials).
    """
    lines: list[str] = []

    entries = plan.get("entries") or []
    if entries:
        lines.append("")
        lines.append("📅 *CUÁNDO:*")
        for e in entries:
            pct = _fmt_num(e.get("pct"), 0)
            lines.append(f"  ✓ {pct}% — {_esc(e.get('trigger'))}")

    no_go = plan.get("no_go_conditions") or []
    if no_go:
        lines.append("")
        lines.append("🛑 *NO COMPRAR SI:*")
        for cond in no_go:
            lines.append(f"  • {_esc(cond)}")

    if plan.get("stop_loss_price") is not None or plan.get("stop_loss_pct") is not None:
        price = _fmt_num(plan.get("stop_loss_price"), 2)
        pct = _fmt_num(plan.get("stop_loss_pct"), 1, signed=True)
        lines.append("")
        lines.append(f"🎯 *STOP LOSS:* {price} \\({pct}%\\)")

    events = plan.get("upcoming_events") or []
    if events:
        lines.append("")
        lines.append("📌 *EVENTOS:*")
        for ev in events:
            lines.append(f"  • {_esc(ev)}")

    return lines


def _render_new_strong(alert: DBAlert) -> str:
    payload: dict[str, Any] = alert.payload or {}
    header = f"{_severity_prefix(alert.severity)} *NEW STRONG SIGNAL* — *{_esc(alert.ticker)}*"
    body = [
        header,
        "",
        f"Action: *{_esc(payload.get('action'))}*",
        f"Total score: {_fmt_num(payload.get('total_score'), 3, signed=True)}",
    ]
    if payload.get("position_size_pct") is not None:
        body.append(f"Target: {_fmt_num(payload.get('position_size_pct'), 1)}% portfolio")
    top = payload.get("top_3_pillars") or []
    if top:
        body.append("")
        body.append("*Top pillars:*")
        for entry in top:
            body.append(
                f"• {_esc(entry.get('pillar'))}: {_fmt_num(entry.get('score'), 3, signed=True)}"
            )
    timing = payload.get("timing_plan")
    if timing:
        body.extend(_render_timing_plan(timing))
    excerpt = payload.get("reasoning_excerpt") or ""
    if excerpt:
        body.append("")
        body.append(_esc(excerpt))
    body.append("")
    body.append(f"_{_user_timestamp(alert)}_")
    return "\n".join(body)


def _render_score_change(alert: DBAlert) -> str:
    payload: dict[str, Any] = alert.payload or {}
    header = f"{_severity_prefix(alert.severity)} *Score change* — *{_esc(alert.ticker)}*"
    body = [
        header,
        "",
        (
            f"{_fmt_num(payload.get('score_previous'), 3, signed=True)} → "
            f"{_fmt_num(payload.get('score_current'), 3, signed=True)} "
            f"\\(Δ {_fmt_num(payload.get('delta'), 3, signed=True)}\\)"
        ),
    ]
    days = payload.get("days_since_previous")
    if days is not None:
        body.append(f"Days since previous: {_fmt_num(days, 2)}")
    movers = payload.get("top_2_pillar_movers") or []
    if movers:
        body.append("")
        body.append("*Top movers:*")
        for entry in movers:
            body.append(
                f"• {_esc(entry.get('pillar'))}: "
                f"{_fmt_num(entry.get('previous'), 3, signed=True)} → "
                f"{_fmt_num(entry.get('current'), 3, signed=True)} "
                f"\\(Δ {_fmt_num(entry.get('delta'), 3, signed=True)}\\)"
            )
    body.append("")
    body.append(f"_{_user_timestamp(alert)}_")
    return "\n".join(body)


def _render_stop_loss(alert: DBAlert) -> str:
    payload: dict[str, Any] = alert.payload or {}
    header = f"{_severity_prefix(alert.severity)} *STOP\\-LOSS* — *{_esc(alert.ticker)}*"
    body = [
        header,
        "",
        f"Cost basis: {_fmt_num(payload.get('cost_basis'), 2)}",
        f"Current price: {_fmt_num(payload.get('current_price'), 2)}",
        f"Loss: {_fmt_num(payload.get('loss_pct'), 2, signed=True)}%",
    ]
    if payload.get("position_value") is not None:
        body.append(f"Position value: {_fmt_num(payload.get('position_value'), 2)}")
    if payload.get("sector"):
        body.append(f"Sector: {_esc(payload.get('sector'))}")
    body.append("")
    body.append(f"_{_user_timestamp(alert)}_")
    return "\n".join(body)


def _render_action_threshold(alert: DBAlert) -> str:
    payload: dict[str, Any] = alert.payload or {}
    header = f"{_severity_prefix(alert.severity)} *Action change* — *{_esc(alert.ticker)}*"
    body = [
        header,
        "",
        f"{_esc(payload.get('action_previous'))} → *{_esc(payload.get('action_current'))}*",
        f"Total score: {_fmt_num(payload.get('total_score_current'), 3, signed=True)}",
        "",
        f"_{_user_timestamp(alert)}_",
    ]
    return "\n".join(body)


_RENDERERS = {
    AlertType.NEW_STRONG_SIGNAL: _render_new_strong,
    AlertType.SIGNIFICANT_SCORE_CHANGE: _render_score_change,
    AlertType.STOP_LOSS_TRIGGERED: _render_stop_loss,
    AlertType.ACTION_THRESHOLD_CROSSED: _render_action_threshold,
}


def render_alert(alert: DBAlert) -> str:
    """Dispatch to the per-type renderer. Returns a MarkdownV2 string."""
    renderer = _RENDERERS[alert.alert_type]
    return renderer(alert)


__all__ = [
    "escape_markdown_v2",
    "render_alert",
]
