"""Pass 3: evaluator — outcome computation from prices.

`compute_outcome` is a pure function: it takes already-fetched ticker and
SPY prices on the entry and target dates and returns the alpha + hit
decision. It reuses `hit_threshold_for_action` from `src.outcomes.models`
to stay consistent with the production outcomes evaluator's notion of
what "right" means for each action class.

`evaluate_run` is the async driver: it walks every backtest_decision in a
run, fetches entry/target closes from a duck-typed `price_source`, and
materializes 30/60/90-day `BacktestOutcomeRow`s. Idempotent: skips
`(decision_id, window_days)` already persisted.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Protocol
from uuid import UUID

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import ActionType
from src.outcomes.models import hit_threshold_for_action

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class OutcomeResult:
    """Pure computation output. Mirrors `BacktestOutcomeRow`'s metric columns."""

    window_days: int
    target_date: date
    price_at_entry: float
    price_at_target: float | None
    spy_return: float | None
    ticker_return: float | None
    alpha: float | None
    hit: bool | None
    truncated: bool


class PriceSource(Protocol):
    """Duck-typed price fetcher. In tests a mock; in production a YFinance wrapper."""

    async def fetch_close(self, ticker: str, on_date: date) -> float | None: ...


def _resolve_threshold(action: str) -> float:
    """Adapt `hit_threshold_for_action(ActionType) -> (float, str)` to a scalar.

    The production helper returns a `(threshold, comparator)` tuple; here we
    only need the magnitude — direction is handled by the caller's branching
    on `action`. For HOLD the helper returns `(0.0, "skip")` which is
    direction-neutral; in the backtest we widen this to a ±2pp band so a
    genuinely sideways outcome counts as a correct HOLD call.
    """
    try:
        threshold, _comparator = hit_threshold_for_action(ActionType(action.upper()))
    except (KeyError, ValueError):
        # Unknown action string — fall back to a conservative 1pp threshold.
        return 0.01
    if action.upper() == "HOLD":
        return 0.02
    return abs(threshold)


def compute_outcome(
    *,
    action: str,
    entry_price: float,
    target_price: float | None,
    spy_entry: float,
    spy_target: float | None,
    window_days: int,
    target_date: date,
    truncated: bool,
) -> OutcomeResult:
    """Pure: compute window return / alpha / hit from already-fetched prices."""
    if truncated or target_price is None or spy_target is None:
        return OutcomeResult(
            window_days=window_days,
            target_date=target_date,
            price_at_entry=entry_price,
            price_at_target=target_price,
            spy_return=None,
            ticker_return=None,
            alpha=None,
            hit=None,
            truncated=True,
        )
    ticker_return = (target_price - entry_price) / entry_price
    spy_return = (spy_target - spy_entry) / spy_entry
    alpha = ticker_return - spy_return
    threshold = _resolve_threshold(action)
    upper = action.upper()
    if upper in {"BUY", "STRONG_BUY", "ACCUMULATE"}:
        hit = alpha > threshold
    elif upper in {"SELL", "STRONG_SELL", "TRIM"}:
        hit = alpha < -threshold
    else:  # HOLD or unknown
        hit = abs(alpha) < threshold
    return OutcomeResult(
        window_days=window_days,
        target_date=target_date,
        price_at_entry=entry_price,
        price_at_target=target_price,
        spy_return=spy_return,
        ticker_return=ticker_return,
        alpha=alpha,
        hit=hit,
        truncated=False,
    )


async def evaluate_run(
    run_id: UUID,
    *,
    db: AsyncSession,
    price_source: PriceSource,
) -> int:
    """For each decision in the run, materialize 30/60/90-day outcomes.

    Idempotent: `(decision_id, window_days)` already in `backtest_outcomes`
    is skipped. Truncated when `target_date > run.date_to` — in that case
    we don't call `price_source.fetch_close` at all for the target_date,
    saving an API hit. Returns the number of newly-written outcome rows.
    """
    from src.db.models import (
        BacktestDecisionRow,
        BacktestOutcomeRow,
        BacktestRunRow,
    )

    run_row = await db.get(BacktestRunRow, run_id)
    if run_row is None:
        raise ValueError(f"run_id {run_id} not found")
    date_to: date = run_row.date_to

    decisions = (
        (await db.execute(select(BacktestDecisionRow).where(BacktestDecisionRow.run_id == run_id)))
        .scalars()
        .all()
    )

    written = 0
    for dec in decisions:
        entry_price = await price_source.fetch_close(dec.ticker, dec.as_of_date)
        spy_entry = await price_source.fetch_close("SPY", dec.as_of_date)
        if entry_price is None or spy_entry is None:
            logger.warning(
                "evaluate_run.skip_missing_entry",
                ticker=dec.ticker,
                as_of=str(dec.as_of_date),
            )
            continue
        for window in (30, 60, 90):
            existing = await db.scalar(
                select(BacktestOutcomeRow.id).where(
                    BacktestOutcomeRow.decision_id == dec.id,
                    BacktestOutcomeRow.window_days == window,
                )
            )
            if existing is not None:
                continue
            target_date = dec.as_of_date + timedelta(days=window)
            truncated = target_date > date_to
            if truncated:
                target_price: float | None = None
                spy_target: float | None = None
            else:
                target_price = await price_source.fetch_close(dec.ticker, target_date)
                spy_target = await price_source.fetch_close("SPY", target_date)
            result = compute_outcome(
                action=dec.action,
                entry_price=float(entry_price),
                target_price=float(target_price) if target_price is not None else None,
                spy_entry=float(spy_entry),
                spy_target=float(spy_target) if spy_target is not None else None,
                window_days=window,
                target_date=target_date,
                truncated=truncated,
            )
            db.add(
                BacktestOutcomeRow(
                    id=uuid.uuid4(),
                    decision_id=dec.id,
                    run_id=run_id,
                    window_days=window,
                    target_date=target_date,
                    price_at_entry=result.price_at_entry,
                    price_at_target=result.price_at_target,
                    spy_return=result.spy_return,
                    ticker_return=result.ticker_return,
                    alpha=result.alpha,
                    hit=result.hit,
                    truncated=result.truncated,
                )
            )
            await db.flush()
            written += 1
    await db.commit()
    return written
