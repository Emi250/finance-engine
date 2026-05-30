"""Alert trigger logic — turn (decision, delta) → inserted Alert rows.

Examines the deterministic `DecisionDelta` and the SPEC §11 risk overrides
attached to the decision. For each trigger that fires, looks up whether
the same (ticker, alert_type) was already emitted within `dedup_window`
hours; if so the row goes in as `SKIPPED_DEDUP` for the audit trail and
is not returned. Otherwise it goes in as `PENDING` and the caller will
hand it to the dispatch worker.

Pure-DB: NEVER touches Telegram. The worker module owns I/O.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Alert as DBAlert
from src.db.models import AlertSeverity, AlertStatus, AlertType
from src.decisions.schemas import DecisionDelta
from src.scoring.base import Decision, RiskOverride

logger = structlog.get_logger(__name__)

DEFAULT_DEDUP_WINDOW_HOURS: int = 24


def _stop_loss_override(decision: Decision) -> RiskOverride | None:
    """Return the stop_loss RiskOverride if one fired, else None."""
    for override in decision.risk_overrides:
        if override.rule == "stop_loss_triggered":
            return override
    return None


def _reasoning_excerpt(decision: Decision, limit: int = 280) -> str:
    text = (decision.reasoning_md or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _top_n_pillar_movers(delta: DecisionDelta, n: int) -> list[dict[str, Any]]:
    """Top-N pillars by absolute delta magnitude, signed."""
    movers = sorted(delta.pillar_deltas, key=lambda p: abs(p.delta), reverse=True)
    return [
        {"pillar": p.pillar, "previous": p.previous, "current": p.current, "delta": p.delta}
        for p in movers[:n]
    ]


def _top_n_pillars(decision: Decision, n: int) -> list[dict[str, Any]]:
    """Top-N pillars across all layers by absolute score (current decision)."""
    flat: list[tuple[str, float]] = []
    for layer in decision.layers:
        for pillar in layer.pillars:
            flat.append((pillar.pillar, float(pillar.score)))
    flat.sort(key=lambda kv: abs(kv[1]), reverse=True)
    return [{"pillar": name, "score": score} for name, score in flat[:n]]


def _timing_plan_payload(decision: Decision) -> dict[str, Any] | None:
    """Serialize the decision's timing plan for the alert payload (SPEC §13).

    Returns `None` when no plan was generated (HOLD/SELL family, AI disabled,
    or Gemini failed) so the template can omit the "📅 CUÁNDO" block cleanly.
    """
    tp = decision.timing_plan
    if tp is None:
        return None
    return {
        "timing_advice": tp.timing_advice,
        "entries": [
            {"pct": e.pct_of_target, "trigger": e.trigger, "conditions": e.conditions}
            for e in tp.entries
        ],
        "stop_loss_price": tp.stop_loss_price,
        "stop_loss_pct": tp.stop_loss_pct,
        "no_go_conditions": tp.no_go_conditions,
        "upcoming_events": tp.upcoming_events,
    }


def _build_payload_new_strong(decision: Decision) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "action": decision.action.value,
        "total_score": decision.total_score,
        "position_size_pct": decision.position_size_pct,
        "top_3_pillars": _top_n_pillars(decision, 3),
        "reasoning_excerpt": _reasoning_excerpt(decision),
    }
    timing = _timing_plan_payload(decision)
    if timing is not None:
        payload["timing_plan"] = timing
    return payload


def _build_payload_score_change(delta: DecisionDelta) -> dict[str, Any]:
    return {
        "score_previous": delta.total_score_previous,
        "score_current": delta.total_score_current,
        "delta": delta.total_score_delta,
        "top_2_pillar_movers": _top_n_pillar_movers(delta, 2),
        "days_since_previous": delta.days_since_previous,
    }


def _build_payload_stop_loss(decision: Decision, override: RiskOverride) -> dict[str, Any]:
    md = override.metadata or {}
    return {
        "cost_basis": md.get("cost_basis"),
        "current_price": md.get("current_price"),
        "loss_pct": md.get("drawdown_pct"),
        "position_value": md.get("position_value"),
        "sector": md.get("sector"),
    }


def _build_payload_action_threshold(delta: DecisionDelta) -> dict[str, Any]:
    return {
        "action_previous": delta.action_previous.value if delta.action_previous else None,
        "action_current": delta.action_current.value,
        "total_score_current": delta.total_score_current,
    }


async def _was_recently_emitted(
    session: AsyncSession,
    *,
    ticker: str,
    alert_type: AlertType,
    now: datetime,
    dedup_window_hours: int,
) -> bool:
    """True iff an alert of the same type for `ticker` exists in the window.

    All statuses count toward the window — including SKIPPED_DEDUP — so
    repeated triggers do not slowly drift past the window by accumulating
    skipped rows.
    """
    horizon = now - timedelta(hours=dedup_window_hours)
    stmt = (
        select(DBAlert.id)
        .where(DBAlert.ticker == ticker)
        .where(DBAlert.alert_type == alert_type)
        .where(DBAlert.created_at > horizon)
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none() is not None


def _build_triggers(
    decision: Decision,
    delta: DecisionDelta,
) -> list[tuple[AlertType, AlertSeverity, dict[str, Any]]]:
    """Decide which alert types should fire for this (decision, delta).

    Order matters for the `action_threshold_crossed` suppression rule —
    we drop ACTION_THRESHOLD_CROSSED when a NEW_STRONG_SIGNAL already
    covers the same news.
    """
    triggers: list[tuple[AlertType, AlertSeverity, dict[str, Any]]] = []

    stop_loss = _stop_loss_override(decision)
    if stop_loss is not None:
        triggers.append(
            (
                AlertType.STOP_LOSS_TRIGGERED,
                AlertSeverity.CRITICAL,
                _build_payload_stop_loss(decision, stop_loss),
            )
        )

    if delta.is_new_strong_signal:
        triggers.append(
            (
                AlertType.NEW_STRONG_SIGNAL,
                AlertSeverity.HIGH,
                _build_payload_new_strong(decision),
            )
        )

    if delta.is_significant_score_change:
        triggers.append(
            (
                AlertType.SIGNIFICANT_SCORE_CHANGE,
                AlertSeverity.NORMAL,
                _build_payload_score_change(delta),
            )
        )

    has_strong = any(t[0] == AlertType.NEW_STRONG_SIGNAL for t in triggers)
    if delta.action_threshold_crossed and not has_strong:
        triggers.append(
            (
                AlertType.ACTION_THRESHOLD_CROSSED,
                AlertSeverity.NORMAL,
                _build_payload_action_threshold(delta),
            )
        )

    return triggers


async def evaluate_and_enqueue_alerts(
    session: AsyncSession,
    decision: Decision,
    delta: DecisionDelta,
    decision_id: int,
    *,
    now: datetime | None = None,
    dedup_window_hours: int = DEFAULT_DEDUP_WINDOW_HOURS,
) -> list[DBAlert]:
    """Insert alerts for each trigger that fires. Returns the PENDING rows.

    De-duplicated rows are still inserted (status=SKIPPED_DEDUP) so the
    audit trail shows why a real Telegram message wasn't sent — but they
    are NOT included in the return value, since the caller only needs to
    know what's left to send.
    """
    ts = now or datetime.now(UTC)
    triggers = _build_triggers(decision, delta)
    log = logger.bind(component="alerts_dispatcher", ticker=decision.ticker)

    enqueued: list[DBAlert] = []
    for alert_type, severity, payload in triggers:
        skipped = await _was_recently_emitted(
            session,
            ticker=decision.ticker,
            alert_type=alert_type,
            now=ts,
            dedup_window_hours=dedup_window_hours,
        )
        status = AlertStatus.SKIPPED_DEDUP if skipped else AlertStatus.PENDING
        row = DBAlert(
            ticker=decision.ticker,
            decision_id=decision_id,
            alert_type=alert_type,
            severity=severity,
            payload=payload,
            status=status,
        )
        session.add(row)
        await session.flush()
        log.info(
            "alert_enqueued",
            alert_id=row.id,
            alert_type=alert_type.value,
            severity=severity.value,
            status=status.value,
        )
        if not skipped:
            enqueued.append(row)

    await session.commit()
    return enqueued


__all__ = [
    "DEFAULT_DEDUP_WINDOW_HOURS",
    "evaluate_and_enqueue_alerts",
]
