"""Unit tests for `src.decisions.delta.compute_decision_delta`.

The DB layer is stubbed via a lightweight mock that returns an in-memory
`DBDecision`-shaped object — these tests focus on the pure delta logic
(thresholds, action-bucket transitions, pillar diffs) without touching
SQL or alembic migrations. DB-backed round-trip tests live in
`test_db_decision_snapshot.py`.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from src.db.models import ActionType as DBActionType
from src.decisions.delta import compute_decision_delta
from src.scoring.base import ActionType

NOW = datetime(2026, 5, 28, 12, 0, tzinfo=UTC)


def _fake_session(previous_row: Any | None) -> MagicMock:
    """Return a mock AsyncSession whose `execute(...).scalar_one_or_none()` yields `previous_row`."""
    session = MagicMock()
    result = MagicMock()
    result.scalar_one_or_none = MagicMock(return_value=previous_row)
    session.execute = AsyncMock(return_value=result)
    return session


def _previous(
    *,
    total_score: float,
    action: ActionType,
    pillar_scores: dict[str, float] | None = None,
    days_ago: float = 3.0,
) -> MagicMock:
    """Construct a DBDecision-shaped mock — only the fields the delta logic reads."""
    row = MagicMock()
    row.total_score = total_score
    row.action = DBActionType(action.value)
    row.pillar_scores = pillar_scores or {}
    row.created_at = NOW - timedelta(days=days_ago)
    return row


# --- DB-backed (in-memory) tests for the SCHEDULED-only filter ---


@pytest.mark.asyncio
async def test_on_demand_recent_does_not_act_as_previous(
    db_session: Any,
) -> None:
    """A recent ON_DEMAND snapshot must not be returned as the previous
    snapshot when an older SCHEDULED snapshot exists."""
    from datetime import date

    from src.db.models import Decision as DBDecision
    from src.db.models import DecisionSource

    older_scheduled = DBDecision(
        ticker="MSFT",
        date=date(2026, 5, 20),
        total_score=0.1,
        action=DBActionType.HOLD,
        position_size=0.0,
        source=DecisionSource.SCHEDULED,
    )
    db_session.add(older_scheduled)
    await db_session.flush()
    # Manually overwrite the created_at to make it the OLDER row.
    older_scheduled.created_at = NOW - timedelta(days=5)
    await db_session.flush()

    recent_on_demand = DBDecision(
        ticker="MSFT",
        date=date(2026, 5, 27),
        total_score=1.5,
        action=DBActionType.BUY,
        position_size=7.5,
        source=DecisionSource.ON_DEMAND,
    )
    db_session.add(recent_on_demand)
    await db_session.flush()
    recent_on_demand.created_at = NOW - timedelta(hours=1)
    await db_session.flush()
    await db_session.commit()

    delta = await compute_decision_delta(
        db_session,
        ticker="MSFT",
        new_total_score=0.6,
        new_action=ActionType.ACCUMULATE,
        new_pillar_scores={},
        now=NOW,
    )
    # Previous should be the OLDER scheduled row (score=0.1), not the
    # recent on-demand row (score=1.5).
    assert delta.has_previous is True
    assert delta.total_score_previous == pytest.approx(0.1)


@pytest.mark.asyncio
async def test_mixed_rows_picks_most_recent_scheduled(db_session: Any) -> None:
    """3 rows persisted: SCHEDULED(old), ON_DEMAND(middle), SCHEDULED(newer).
    The picker must return SCHEDULED(newer) and skip the ON_DEMAND middle."""
    from datetime import date

    from src.db.models import Decision as DBDecision
    from src.db.models import DecisionSource

    rows = [
        (NOW - timedelta(days=10), DecisionSource.SCHEDULED, 0.0),
        (NOW - timedelta(days=5), DecisionSource.ON_DEMAND, 1.0),
        (NOW - timedelta(days=1), DecisionSource.SCHEDULED, 0.4),
    ]
    for created_at, src, score in rows:
        row = DBDecision(
            ticker="MSFT",
            date=date(2026, 5, 1),
            total_score=score,
            action=DBActionType.HOLD,
            position_size=0.0,
            source=src,
        )
        db_session.add(row)
        await db_session.flush()
        row.created_at = created_at
        await db_session.flush()
    await db_session.commit()

    delta = await compute_decision_delta(
        db_session,
        ticker="MSFT",
        new_total_score=0.7,
        new_action=ActionType.ACCUMULATE,
        new_pillar_scores={},
        now=NOW,
    )
    # Newer SCHEDULED score=0.4 wins.
    assert delta.total_score_previous == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_only_on_demand_means_no_previous(db_session: Any) -> None:
    """has_previous=False when only ON_DEMAND rows exist."""
    from datetime import date

    from src.db.models import Decision as DBDecision
    from src.db.models import DecisionSource

    on_demand = DBDecision(
        ticker="MSFT",
        date=date(2026, 5, 27),
        total_score=1.5,
        action=DBActionType.BUY,
        position_size=7.5,
        source=DecisionSource.ON_DEMAND,
    )
    db_session.add(on_demand)
    await db_session.commit()

    delta = await compute_decision_delta(
        db_session,
        ticker="MSFT",
        new_total_score=0.6,
        new_action=ActionType.ACCUMULATE,
        new_pillar_scores={},
        now=NOW,
    )
    assert delta.has_previous is False


@pytest.mark.asyncio
async def test_no_previous_snapshot_returns_has_previous_false() -> None:
    session = _fake_session(None)
    delta = await compute_decision_delta(
        session,
        ticker="MSFT",
        new_total_score=0.6,
        new_action=ActionType.ACCUMULATE,
        new_pillar_scores={"smart_money": 0.5, "earnings_momentum": 1.0},
        now=NOW,
    )
    assert delta.has_previous is False
    assert delta.total_score_delta is None
    assert delta.days_since_previous is None
    assert delta.pillar_deltas == []
    assert delta.is_new_strong_signal is False
    assert delta.action_threshold_crossed is False
    assert delta.action_changed is False


@pytest.mark.asyncio
async def test_with_previous_score_delta_and_days_since_populated() -> None:
    prev = _previous(total_score=0.1, action=ActionType.HOLD, days_ago=3.0)
    session = _fake_session(prev)
    delta = await compute_decision_delta(
        session,
        ticker="MSFT",
        new_total_score=0.6,
        new_action=ActionType.ACCUMULATE,
        new_pillar_scores={},
        now=NOW,
    )
    assert delta.has_previous is True
    assert delta.total_score_previous == pytest.approx(0.1)
    assert delta.total_score_current == pytest.approx(0.6)
    assert delta.total_score_delta == pytest.approx(0.5)
    assert delta.days_since_previous == pytest.approx(3.0, rel=1e-3)


@pytest.mark.asyncio
async def test_action_change_from_accumulate_to_hold_sets_both_flags() -> None:
    prev = _previous(total_score=0.4, action=ActionType.ACCUMULATE, days_ago=1.0)
    session = _fake_session(prev)
    delta = await compute_decision_delta(
        session,
        ticker="MSFT",
        new_total_score=0.2,
        new_action=ActionType.HOLD,
        new_pillar_scores={},
        now=NOW,
    )
    assert delta.action_changed is True
    assert delta.action_threshold_crossed is True
    assert delta.action_previous == ActionType.ACCUMULATE
    assert delta.action_current == ActionType.HOLD


@pytest.mark.asyncio
async def test_significant_score_change_within_window() -> None:
    """|Δscore|=0.6 over 3 days → flag fires."""
    prev = _previous(total_score=0.0, action=ActionType.HOLD, days_ago=3.0)
    session = _fake_session(prev)
    delta = await compute_decision_delta(
        session,
        ticker="MSFT",
        new_total_score=0.6,
        new_action=ActionType.ACCUMULATE,
        new_pillar_scores={},
        now=NOW,
    )
    assert delta.is_significant_score_change is True


@pytest.mark.asyncio
async def test_significant_score_change_outside_window_does_not_fire() -> None:
    """|Δscore|=0.6 over 10 days → outside the 7-day window."""
    prev = _previous(total_score=0.0, action=ActionType.HOLD, days_ago=10.0)
    session = _fake_session(prev)
    delta = await compute_decision_delta(
        session,
        ticker="MSFT",
        new_total_score=0.6,
        new_action=ActionType.ACCUMULATE,
        new_pillar_scores={},
        now=NOW,
    )
    assert delta.is_significant_score_change is False


@pytest.mark.asyncio
async def test_score_change_below_threshold_does_not_fire() -> None:
    """|Δscore|=0.3 in 2 days → below the 0.5 threshold."""
    prev = _previous(total_score=0.0, action=ActionType.HOLD, days_ago=2.0)
    session = _fake_session(prev)
    delta = await compute_decision_delta(
        session,
        ticker="MSFT",
        new_total_score=0.3,
        new_action=ActionType.ACCUMULATE,
        new_pillar_scores={},
        now=NOW,
    )
    assert delta.is_significant_score_change is False


@pytest.mark.asyncio
async def test_new_strong_buy_from_accumulate_fires_strong_signal_flag() -> None:
    prev = _previous(total_score=0.4, action=ActionType.ACCUMULATE, days_ago=1.0)
    session = _fake_session(prev)
    delta = await compute_decision_delta(
        session,
        ticker="MSFT",
        new_total_score=1.7,
        new_action=ActionType.STRONG_BUY,
        new_pillar_scores={},
        now=NOW,
    )
    assert delta.is_new_strong_signal is True


@pytest.mark.asyncio
async def test_already_in_strong_buy_does_not_re_fire_strong_signal_flag() -> None:
    """Already in STRONG_BUY → no re-trigger when staying there."""
    prev = _previous(total_score=1.7, action=ActionType.STRONG_BUY, days_ago=1.0)
    session = _fake_session(prev)
    delta = await compute_decision_delta(
        session,
        ticker="MSFT",
        new_total_score=1.8,
        new_action=ActionType.STRONG_BUY,
        new_pillar_scores={},
        now=NOW,
    )
    assert delta.is_new_strong_signal is False
    assert delta.action_changed is False


@pytest.mark.asyncio
async def test_pillar_delta_reports_only_changed_pillars() -> None:
    prev = _previous(
        total_score=0.4,
        action=ActionType.ACCUMULATE,
        pillar_scores={"smart_money": 0.5, "earnings_momentum": 1.0, "valuation": 0.0},
        days_ago=1.0,
    )
    session = _fake_session(prev)
    delta = await compute_decision_delta(
        session,
        ticker="MSFT",
        new_total_score=0.6,
        new_action=ActionType.ACCUMULATE,
        new_pillar_scores={
            # smart_money unchanged
            "smart_money": 0.5,
            # earnings_momentum changed by +0.5
            "earnings_momentum": 1.5,
            # valuation unchanged
            "valuation": 0.0,
        },
        now=NOW,
    )
    pillars_changed = {p.pillar: p for p in delta.pillar_deltas}
    assert set(pillars_changed) == {"earnings_momentum"}
    em = pillars_changed["earnings_momentum"]
    assert em.previous == pytest.approx(1.0)
    assert em.current == pytest.approx(1.5)
    assert em.delta == pytest.approx(0.5)
