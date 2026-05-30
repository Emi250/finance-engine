"""Unit tests for `src.alerts.dispatcher.evaluate_and_enqueue_alerts`.

Uses the in-memory aiosqlite `db_session` fixture so the alerts table is
real (rows are inserted, indexes work, de-dup queries hit). Decisions
are constructed in-memory — the dispatcher doesn't read decisions back
from the DB, it just needs an existing `decisions.id` to FK against.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from src.alerts.dispatcher import evaluate_and_enqueue_alerts
from src.db.models import ActionType as DBActionType
from src.db.models import Alert as DBAlert
from src.db.models import AlertSeverity, AlertStatus, AlertType
from src.db.models import Decision as DBDecision
from src.decisions.schemas import DecisionDelta
from src.scoring.base import ActionType, Decision, LayerScore, PillarScore, RiskOverride

NOW = datetime(2026, 5, 28, 12, 0, tzinfo=UTC)


def _decision(
    ticker: str = "MSFT",
    action: ActionType = ActionType.ACCUMULATE,
    total_score: float = 0.6,
    risk_overrides: list[RiskOverride] | None = None,
    reasoning_md: str = "Healthy fundamentals; sector tailwind.",
) -> Decision:
    pillar = PillarScore(pillar="smart_money", score=0.7, weight=0.3, signals=[])
    layer = LayerScore(
        layer="selection",
        score=0.5,
        weight=0.5,
        pillars=[pillar],
        computed_at=NOW,
    )
    return Decision(
        ticker=ticker,
        timestamp=NOW,
        total_score=total_score,
        action=action,
        position_size_pct=5.0,
        layers=[layer],
        reasoning_md=reasoning_md,
        timing_plan=None,
        confidence=0.7,
        risk_overrides=risk_overrides or [],
        claude_overrides=[],
    )


def _delta(
    *,
    is_new_strong: bool = False,
    is_significant: bool = False,
    action_crossed: bool = False,
    action_current: ActionType = ActionType.ACCUMULATE,
    action_previous: ActionType | None = ActionType.HOLD,
    score_current: float = 0.6,
    score_previous: float | None = 0.0,
    days_since: float | None = 3.0,
) -> DecisionDelta:
    return DecisionDelta(
        ticker="MSFT",
        has_previous=action_previous is not None,
        previous_timestamp=NOW - timedelta(days=days_since or 0),
        days_since_previous=days_since,
        total_score_current=score_current,
        total_score_previous=score_previous,
        total_score_delta=(score_current - score_previous if score_previous is not None else None),
        action_current=action_current,
        action_previous=action_previous,
        action_changed=action_crossed,
        pillar_deltas=[],
        is_significant_score_change=is_significant,
        is_new_strong_signal=is_new_strong,
        action_threshold_crossed=action_crossed,
    )


def _stop_loss_override() -> RiskOverride:
    return RiskOverride(
        rule="stop_loss_triggered",
        original_action=ActionType.ACCUMULATE,
        new_action=ActionType.SELL,
        original_position_size_pct=5.0,
        new_position_size_pct=-100.0,
        reason="Stop-loss",
        metadata={"current_price": 80.0, "cost_basis": 100.0, "drawdown_pct": -20.0},
    )


async def _create_decision_row(db: AsyncSession, ticker: str = "MSFT") -> int:
    row = DBDecision(
        ticker=ticker,
        date=NOW.date(),
        total_score=0.6,
        action=DBActionType.ACCUMULATE,
        position_size=5.0,
    )
    db.add(row)
    await db.flush()
    assert row.id is not None
    return row.id


@pytest.mark.asyncio
async def test_new_strong_signal_creates_high_alert(db_session: AsyncSession) -> None:
    decision_id = await _create_decision_row(db_session)
    decision = _decision(action=ActionType.STRONG_BUY, total_score=1.7)
    delta = _delta(is_new_strong=True, action_current=ActionType.STRONG_BUY)

    enqueued = await evaluate_and_enqueue_alerts(
        db_session, decision=decision, delta=delta, decision_id=decision_id, now=NOW
    )

    assert len(enqueued) == 1
    assert enqueued[0].alert_type == AlertType.NEW_STRONG_SIGNAL
    assert enqueued[0].severity == AlertSeverity.HIGH
    assert enqueued[0].status == AlertStatus.PENDING


@pytest.mark.asyncio
async def test_stop_loss_in_risk_overrides_creates_critical_alert(
    db_session: AsyncSession,
) -> None:
    decision_id = await _create_decision_row(db_session)
    decision = _decision(action=ActionType.SELL, risk_overrides=[_stop_loss_override()])
    delta = _delta()  # no flags

    enqueued = await evaluate_and_enqueue_alerts(
        db_session, decision=decision, delta=delta, decision_id=decision_id, now=NOW
    )

    assert len(enqueued) == 1
    assert enqueued[0].alert_type == AlertType.STOP_LOSS_TRIGGERED
    assert enqueued[0].severity == AlertSeverity.CRITICAL
    assert enqueued[0].payload["current_price"] == 80.0
    assert enqueued[0].payload["cost_basis"] == 100.0


@pytest.mark.asyncio
async def test_significant_score_change_and_stop_loss_both_fire(
    db_session: AsyncSession,
) -> None:
    decision_id = await _create_decision_row(db_session)
    decision = _decision(risk_overrides=[_stop_loss_override()])
    delta = _delta(is_significant=True)

    enqueued = await evaluate_and_enqueue_alerts(
        db_session, decision=decision, delta=delta, decision_id=decision_id, now=NOW
    )

    types = {a.alert_type for a in enqueued}
    assert types == {AlertType.STOP_LOSS_TRIGGERED, AlertType.SIGNIFICANT_SCORE_CHANGE}


@pytest.mark.asyncio
async def test_action_threshold_alone_creates_normal_alert(db_session: AsyncSession) -> None:
    decision_id = await _create_decision_row(db_session)
    decision = _decision()
    delta = _delta(
        action_crossed=True,
        action_previous=ActionType.HOLD,
        action_current=ActionType.ACCUMULATE,
    )

    enqueued = await evaluate_and_enqueue_alerts(
        db_session, decision=decision, delta=delta, decision_id=decision_id, now=NOW
    )

    assert len(enqueued) == 1
    assert enqueued[0].alert_type == AlertType.ACTION_THRESHOLD_CROSSED
    assert enqueued[0].severity == AlertSeverity.NORMAL


@pytest.mark.asyncio
async def test_action_threshold_suppressed_when_new_strong_fires(
    db_session: AsyncSession,
) -> None:
    """If NEW_STRONG_SIGNAL covers the same event, don't duplicate via ACTION_THRESHOLD."""
    decision_id = await _create_decision_row(db_session)
    decision = _decision(action=ActionType.STRONG_BUY, total_score=1.7)
    delta = _delta(
        is_new_strong=True,
        action_crossed=True,
        action_previous=ActionType.ACCUMULATE,
        action_current=ActionType.STRONG_BUY,
    )

    enqueued = await evaluate_and_enqueue_alerts(
        db_session, decision=decision, delta=delta, decision_id=decision_id, now=NOW
    )

    types = {a.alert_type for a in enqueued}
    assert types == {AlertType.NEW_STRONG_SIGNAL}


@pytest.mark.asyncio
async def test_dedup_skips_recent_same_type(db_session: AsyncSession) -> None:
    decision_id = await _create_decision_row(db_session)
    # Plant a recent alert of the same type.
    db_session.add(
        DBAlert(
            ticker="MSFT",
            decision_id=decision_id,
            alert_type=AlertType.NEW_STRONG_SIGNAL,
            severity=AlertSeverity.HIGH,
            payload={},
            status=AlertStatus.SENT,
            created_at=NOW - timedelta(hours=2),
        )
    )
    await db_session.commit()

    decision = _decision(action=ActionType.STRONG_BUY, total_score=1.7)
    delta = _delta(is_new_strong=True, action_current=ActionType.STRONG_BUY)
    enqueued = await evaluate_and_enqueue_alerts(
        db_session, decision=decision, delta=delta, decision_id=decision_id, now=NOW
    )

    # Returned list is empty (skipped)…
    assert enqueued == []
    # …but the SKIPPED_DEDUP row was persisted for the audit trail.
    rows = (
        (
            await db_session.execute(
                select(DBAlert)
                .where(DBAlert.alert_type == AlertType.NEW_STRONG_SIGNAL)
                .where(DBAlert.status == AlertStatus.SKIPPED_DEDUP)
            )
        )
        .scalars()
        .all()
    )
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_dedup_distinct_types_both_pass(db_session: AsyncSession) -> None:
    decision_id = await _create_decision_row(db_session)
    db_session.add(
        DBAlert(
            ticker="MSFT",
            decision_id=decision_id,
            alert_type=AlertType.SIGNIFICANT_SCORE_CHANGE,
            severity=AlertSeverity.NORMAL,
            payload={},
            status=AlertStatus.SENT,
            created_at=NOW - timedelta(hours=2),
        )
    )
    await db_session.commit()

    decision = _decision(action=ActionType.STRONG_BUY, total_score=1.7)
    delta = _delta(is_new_strong=True, is_significant=True, action_current=ActionType.STRONG_BUY)
    enqueued = await evaluate_and_enqueue_alerts(
        db_session, decision=decision, delta=delta, decision_id=decision_id, now=NOW
    )

    types = {a.alert_type for a in enqueued}
    assert types == {AlertType.NEW_STRONG_SIGNAL}  # SCORE_CHANGE was deduped


@pytest.mark.asyncio
async def test_custom_dedup_window_lets_older_alert_pass(
    db_session: AsyncSession,
) -> None:
    decision_id = await _create_decision_row(db_session)
    # Same-type alert 5h ago — would dedup at 24h window, but pass at 1h.
    db_session.add(
        DBAlert(
            ticker="MSFT",
            decision_id=decision_id,
            alert_type=AlertType.NEW_STRONG_SIGNAL,
            severity=AlertSeverity.HIGH,
            payload={},
            status=AlertStatus.SENT,
            created_at=NOW - timedelta(hours=5),
        )
    )
    await db_session.commit()

    decision = _decision(action=ActionType.STRONG_BUY, total_score=1.7)
    delta = _delta(is_new_strong=True, action_current=ActionType.STRONG_BUY)
    enqueued = await evaluate_and_enqueue_alerts(
        db_session,
        decision=decision,
        delta=delta,
        decision_id=decision_id,
        now=NOW,
        dedup_window_hours=1,
    )

    assert len(enqueued) == 1


@pytest.mark.asyncio
async def test_no_flags_no_alerts(db_session: AsyncSession) -> None:
    decision_id = await _create_decision_row(db_session)
    decision = _decision()
    delta = _delta()  # nothing fires

    enqueued = await evaluate_and_enqueue_alerts(
        db_session, decision=decision, delta=delta, decision_id=decision_id, now=NOW
    )

    assert enqueued == []


@pytest.mark.asyncio
async def test_alert_payload_fields_persisted(db_session: AsyncSession) -> None:
    decision_id = await _create_decision_row(db_session)
    decision = _decision(action=ActionType.STRONG_BUY, total_score=1.8)
    delta = _delta(
        is_new_strong=True,
        is_significant=True,
        score_previous=0.5,
        score_current=1.8,
        days_since=2.0,
        action_current=ActionType.STRONG_BUY,
    )

    enqueued = await evaluate_and_enqueue_alerts(
        db_session, decision=decision, delta=delta, decision_id=decision_id, now=NOW
    )

    by_type = {a.alert_type: a for a in enqueued}
    strong = by_type[AlertType.NEW_STRONG_SIGNAL]
    assert strong.payload["action"] == "STRONG_BUY"
    assert strong.payload["total_score"] == pytest.approx(1.8)
    assert isinstance(strong.payload["top_3_pillars"], list)
    assert strong.payload["reasoning_excerpt"]  # non-empty

    score_change = by_type[AlertType.SIGNIFICANT_SCORE_CHANGE]
    assert score_change.payload["score_previous"] == pytest.approx(0.5)
    assert score_change.payload["score_current"] == pytest.approx(1.8)
    assert score_change.payload["delta"] == pytest.approx(1.3)
    assert score_change.payload["days_since_previous"] == pytest.approx(2.0)


def test_build_payload_new_strong_serializes_timing_plan() -> None:
    """A decision carrying a TimingPlan surfaces it in the NEW_STRONG payload."""
    from src.alerts.dispatcher import _build_payload_new_strong
    from src.scoring.base import EntryStep, TimingPlan

    decision = _decision(action=ActionType.STRONG_BUY, total_score=1.8)
    decision.timing_plan = TimingPlan(
        timing_advice="scale_in",
        entries=[EntryStep(pct_of_target=60, trigger="market_open")],
        stop_loss_price=165.0,
        stop_loss_pct=-15.0,
        no_go_conditions=["VIX>25", "gap_up>3%"],
        upcoming_events=["Earnings 2026-08-27"],
        narrative="x",
        generated_at=NOW,
    )

    payload = _build_payload_new_strong(decision)

    assert payload["position_size_pct"] == pytest.approx(5.0)
    tp = payload["timing_plan"]
    assert tp["timing_advice"] == "scale_in"
    assert tp["entries"][0]["pct"] == 60
    assert tp["stop_loss_pct"] == -15.0
    assert tp["no_go_conditions"] == ["VIX>25", "gap_up>3%"]


def test_build_payload_new_strong_omits_timing_plan_when_absent() -> None:
    from src.alerts.dispatcher import _build_payload_new_strong

    payload = _build_payload_new_strong(_decision(action=ActionType.STRONG_BUY))
    assert "timing_plan" not in payload
