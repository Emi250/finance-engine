"""Layer 2 — eliminating filters (SPEC §6).

Filters run **before** any Layer 2 scoring. A ticker that fails any filter is
eliminated from the universe for that cycle (the SPEC encodes this as a special
sentinel score of -3, but conceptually it short-circuits scoring — there is no
point computing pillars for a name we won't trade). The score sentinel itself
lives in the aggregator, not here; this module only decides pass/fail.

The five filters, verbatim from SPEC §6:

| # | Predicate                                              | Rationale            |
|---|--------------------------------------------------------|----------------------|
| 1 | `volume_30d_avg < 5_000_000`                           | Liquidity floor      |
| 2 | `insider_net_value_30d < -5_000_000`                   | Mass insider selling |
| 3 | `eps_revisions_up_pct_90d < 30`                        | Negative momentum    |
| 4 | `price < SMA200_weekly AND price < SMA50_weekly`       | Clear downtrend      |
| 5 | `market_cap < 500_000_000` (unless small-cap opt-in)   | Smallcap exclusion   |

**Missing data**: a filter whose required input is `None` is skipped (the
ticker is **not** eliminated on that filter alone). The skipped filter name is
returned via the third tuple element of `apply_filters` so callers can decide
whether to gate scoring on data freshness. This is the conservative-on-data
choice the user already made in `compute_layer1`: don't penalize on absent
inputs, just narrow what we know.

**`small_cap_opt_in`**: SPEC §6 names the carve-out ("a menos que opt-in") and
the watchlist puts VIST in `SMALL_CAP_EXCEPTIONS`. The caller is responsible
for deriving this flag from `settings.small_cap_list`; this module just honors
the bool.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


class TickerFilterInput(BaseModel):
    """Inputs the eliminating filters need.

    All numeric fields are nullable: a `None` means the data source didn't
    return a value for that ticker yet (e.g. EPS revisions before FMP is wired).
    The filter that depends on a `None` is skipped, not failed.
    """

    ticker: str
    volume_30d_avg: float | None = Field(default=None, ge=0)
    insider_net_value_30d: float | None = None  # signed: positive = net buying
    eps_revisions_up_pct_90d: float | None = Field(default=None, ge=0, le=100)
    price: float | None = Field(default=None, ge=0)
    sma50_weekly: float | None = Field(default=None, ge=0)
    sma200_weekly: float | None = Field(default=None, ge=0)
    market_cap: float | None = Field(default=None, ge=0)
    small_cap_opt_in: bool = False


# ===== Per-filter predicates =====
#
# Each predicate returns `None` if it cannot evaluate (missing input), `True`
# if the ticker **fails** the filter (eliminated), or `False` if it passes.


def _fail_low_volume(t: TickerFilterInput) -> bool | None:
    if t.volume_30d_avg is None:
        return None
    return t.volume_30d_avg < 5_000_000


def _fail_insider_selling(t: TickerFilterInput) -> bool | None:
    if t.insider_net_value_30d is None:
        return None
    return t.insider_net_value_30d < -5_000_000


def _fail_eps_revisions(t: TickerFilterInput) -> bool | None:
    if t.eps_revisions_up_pct_90d is None:
        return None
    return t.eps_revisions_up_pct_90d < 30.0


def _fail_weekly_downtrend(t: TickerFilterInput) -> bool | None:
    if t.price is None or t.sma50_weekly is None or t.sma200_weekly is None:
        return None
    return t.price < t.sma200_weekly and t.price < t.sma50_weekly


def _fail_smallcap(t: TickerFilterInput) -> bool | None:
    if t.market_cap is None:
        return None
    if t.small_cap_opt_in:
        return False
    return t.market_cap < 500_000_000


@dataclass(frozen=True)
class FilterRule:
    name: str
    description: str
    predicate: Callable[[TickerFilterInput], bool | None]


ELIMINATING_FILTERS: tuple[FilterRule, ...] = (
    FilterRule(
        name="low_volume_30d",
        description="volume_30d_avg < 5,000,000",
        predicate=_fail_low_volume,
    ),
    FilterRule(
        name="insider_mass_selling_30d",
        description="insider_net_value_30d < -5,000,000",
        predicate=_fail_insider_selling,
    ),
    FilterRule(
        name="eps_revisions_negative_90d",
        description="eps_revisions_up_pct_90d < 30",
        predicate=_fail_eps_revisions,
    ),
    FilterRule(
        name="weekly_downtrend",
        description="price < SMA200_weekly AND price < SMA50_weekly",
        predicate=_fail_weekly_downtrend,
    ),
    FilterRule(
        name="smallcap_excluded",
        description="market_cap < 500,000,000 (unless small_cap_opt_in)",
        predicate=_fail_smallcap,
    ),
)


def apply_filters(
    ticker_data: TickerFilterInput,
) -> tuple[bool, list[str]]:
    """Run all eliminating filters against a single ticker's inputs.

    Returns `(passes, reasons_failed)`:
      - `passes` is `True` iff no filter fired (skipped filters don't count).
      - `reasons_failed` lists the human-readable descriptions of every filter
        that fired. Empty when `passes` is `True`.

    Filters with missing inputs (predicate → `None`) are skipped and logged via
    `structlog` at `info` level under the `filter_skipped` event so callers can
    track data-coverage gaps without surfacing them as failures.
    """
    failed: list[str] = []
    skipped: list[str] = []

    for rule in ELIMINATING_FILTERS:
        result = rule.predicate(ticker_data)
        if result is None:
            skipped.append(rule.name)
            continue
        if result is True:
            failed.append(rule.description)

    if skipped:
        logger.info(
            "filter_skipped",
            ticker=ticker_data.ticker,
            skipped=skipped,
        )

    passes = not failed
    logger.info(
        "filters_evaluated",
        ticker=ticker_data.ticker,
        passes=passes,
        failed=failed,
    )
    return passes, failed


__all__ = [
    "ELIMINATING_FILTERS",
    "FilterRule",
    "TickerFilterInput",
    "apply_filters",
]
