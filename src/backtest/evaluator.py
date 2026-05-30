"""Pass 3: evaluator — outcome computation from prices.

`compute_outcome` is a pure function: it takes already-fetched ticker and
SPY prices on the entry and target dates and returns the alpha + hit
decision. It reuses `hit_threshold_for_action` from `src.outcomes.models`
to stay consistent with the production outcomes evaluator's notion of
what "right" means for each action class.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from src.db.models import ActionType
from src.outcomes.models import hit_threshold_for_action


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
