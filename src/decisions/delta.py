"""Delta computation between a newly-computed decision and the previous snapshot.

Reads the latest persisted `decisions` row for the ticker from the DB and
compares it against the in-flight new decision. NEVER inserts anything —
the orchestrator is responsible for calling this *before* persisting the
new snapshot, otherwise the new row would compare against itself.

The flags emitted here (`is_significant_score_change`, `is_new_strong_signal`,
`action_threshold_crossed`) are the alert-worthy events SPEC §13 keys off
of. Centralizing them here keeps the alerts module a thin dispatcher.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Decision as DBDecision
from src.db.models import DecisionSource
from src.decisions.schemas import DecisionDelta, PillarDelta
from src.scoring.base import ActionType

# SPEC §13 thresholds. Kept module-level so tests can read them without
# duplicating the magic numbers.
SIGNIFICANT_SCORE_DELTA: float = 0.5
SIGNIFICANT_SCORE_WINDOW_DAYS: float = 7.0
STRONG_ACTIONS: frozenset[ActionType] = frozenset({ActionType.STRONG_BUY, ActionType.STRONG_SELL})


async def _load_latest_snapshot(session: AsyncSession, ticker: str) -> DBDecision | None:
    """Return the most recent SCHEDULED `decisions` row for `ticker`, or None.

    Filters to `source = SCHEDULED` so interactive dashboard hits (which
    persist ON_DEMAND) never act as the previous snapshot for delta /
    alert detection — otherwise opening the dashboard would mask real
    score changes between scheduled runs.

    Orders by `created_at DESC` (matches the `ix_decisions_ticker_created_at`
    index) so this is a single index seek even with thousands of rows.
    """
    stmt = (
        select(DBDecision)
        .where(DBDecision.ticker == ticker)
        .where(DBDecision.source == DecisionSource.SCHEDULED)
        .order_by(desc(DBDecision.created_at))
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


def _diff_pillars(previous: dict[str, float], current: dict[str, float]) -> list[PillarDelta]:
    """One PillarDelta per pillar present in BOTH snapshots whose score changed.

    Pillars that appeared or disappeared between snapshots (rare — happens
    when L2 transitions in/out of ETF bypass or filter elimination) are
    skipped silently. The score equality check uses a tiny epsilon so that
    floating-point round-trips through JSONB don't produce phantom deltas.
    """
    out: list[PillarDelta] = []
    for pillar, current_score in sorted(current.items()):
        if pillar not in previous:
            continue
        prev_score = float(previous[pillar])
        cur_score = float(current_score)
        if abs(cur_score - prev_score) < 1e-9:
            continue
        out.append(
            PillarDelta(
                pillar=pillar,
                previous=prev_score,
                current=cur_score,
                delta=round(cur_score - prev_score, 6),
            )
        )
    return out


def _build_no_previous_delta(
    ticker: str,
    new_total_score: float,
    new_action: ActionType,
) -> DecisionDelta:
    """Delta for a ticker with no prior snapshot — only the strong-signal flag can fire."""
    return DecisionDelta(
        ticker=ticker,
        has_previous=False,
        previous_timestamp=None,
        days_since_previous=None,
        total_score_current=new_total_score,
        total_score_previous=None,
        total_score_delta=None,
        action_current=new_action,
        action_previous=None,
        action_changed=False,
        pillar_deltas=[],
        is_significant_score_change=False,
        is_new_strong_signal=new_action in STRONG_ACTIONS,
        action_threshold_crossed=False,
    )


async def compute_decision_delta(
    session: AsyncSession,
    ticker: str,
    new_total_score: float,
    new_action: ActionType,
    new_pillar_scores: dict[str, float],
    now: datetime,
) -> DecisionDelta:
    """Load the latest persisted snapshot for `ticker` and compute a delta against it.

    NEVER persists. Caller must invoke this *before* inserting the new
    snapshot — otherwise the function would compare the new decision
    against itself.

    When no previous row exists, returns a "no previous" delta where all
    numeric deltas are None and only `is_new_strong_signal` can be True.
    """
    previous = await _load_latest_snapshot(session, ticker)
    if previous is None:
        return _build_no_previous_delta(ticker, new_total_score, new_action)

    prev_score = float(previous.total_score)
    score_delta = new_total_score - prev_score

    # `previous.created_at` is a TIMESTAMPTZ on Postgres → tz-aware, but
    # SQLite (used in tests) returns naive datetimes. `now` is required to
    # be tz-aware (the engine passes datetime.now(UTC)). Promote a naive
    # `prev_ts` to UTC so the arithmetic is well-defined either way.
    prev_ts = previous.created_at
    if prev_ts.tzinfo is None:
        prev_ts = prev_ts.replace(tzinfo=UTC)
    days_since = (now - prev_ts).total_seconds() / 86_400.0

    prev_action = ActionType(previous.action.value)
    action_changed = new_action != prev_action

    prev_pillars = cast(dict[str, float], previous.pillar_scores or {})
    pillar_deltas = _diff_pillars(prev_pillars, new_pillar_scores)

    is_significant = (
        abs(score_delta) > SIGNIFICANT_SCORE_DELTA and days_since < SIGNIFICANT_SCORE_WINDOW_DAYS
    )
    is_new_strong = new_action in STRONG_ACTIONS and prev_action not in STRONG_ACTIONS

    return DecisionDelta(
        ticker=ticker,
        has_previous=True,
        previous_timestamp=prev_ts,
        days_since_previous=round(days_since, 4),
        total_score_current=new_total_score,
        total_score_previous=prev_score,
        total_score_delta=round(score_delta, 6),
        action_current=new_action,
        action_previous=prev_action,
        action_changed=action_changed,
        pillar_deltas=pillar_deltas,
        is_significant_score_change=is_significant,
        is_new_strong_signal=is_new_strong,
        action_threshold_crossed=action_changed,
    )


__all__ = [
    "SIGNIFICANT_SCORE_DELTA",
    "SIGNIFICANT_SCORE_WINDOW_DAYS",
    "STRONG_ACTIONS",
    "compute_decision_delta",
]
