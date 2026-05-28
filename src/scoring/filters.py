"""Layer 2 — eliminating filters (SPEC §6).

Filters run **before** any Layer 2 scoring. A ticker that fails any filter is
eliminated from the universe for that cycle (the SPEC encodes this as a special
sentinel score of -3, but conceptually it short-circuits scoring — there is no
point computing pillars for a name we won't trade). The score sentinel itself
lives in the aggregator, not here; this module only decides pass/fail.

The five filters, mapped to what we can actually compute on yfinance today:

| # | SPEC §6 predicate                                       | Implementation             |
|---|---------------------------------------------------------|----------------------------|
| 1 | `dollar_volume_30d < $5,000,000`                        | shares × close, yfinance   |
| 2 | `insider_net_value_30d < -5_000_000`                    | openinsider (stubbed)      |
| 3 | `eps_revisions_up_pct_90d < 30`                         | proxy: mean EPS estimate   |
|   |                                                         | dropped >5% in 90d         |
| 4 | `price < SMA200_weekly AND price < SMA50_weekly`        | yfinance weekly history    |
| 5 | `market_cap < 500_000_000` (unless small-cap opt-in)    | yfinance `Ticker.info`     |

### Filter 1 — why dollar volume, not share volume

Liquidity in the market that matters is **money traded**, not shares. The
previous implementation tested `shares_30d_avg < 5,000,000`, which fired
incorrectly on high-priced names: MELI at ~$1,650 with ~600k daily shares
traded is ~$1B of daily flow — perfectly liquid for any retail-scale
position — but the share-count filter eliminated it. Switching to
`shares_avg × close` removes that false positive while keeping genuinely
illiquid names (small share counts at small prices) on the kill list.

### Filter 3 deviation (yfinance limitation)

SPEC §6 wants "% of analysts revising up" — a per-analyst count yfinance
doesn't expose. Until FMP / TipRanks lands, we proxy with: did the *mean*
EPS estimate for the current quarter drop >5% in the last 90 days?
Directional information without the per-analyst granularity, but it
catches the failure case the SPEC filter targets (negative momentum).

### Predicate convention

Every predicate returns `(passes, reason)`:

- `(None, None)` → input missing, filter skipped (not eliminated)
- `(True, None)` → ticker passes this filter
- `(False, "...")` → ticker eliminated; reason is rendered into the
  `LayerScore.metadata["reasons"]` list. The reason may include the actual
  value that fired (e.g. `"EPS estimate dropped -7.3% in 90d"`) — that's
  why per-predicate dynamic strings exist instead of relying on a single
  static `FilterRule.description`.

`small_cap_opt_in` short-circuits the smallcap filter. Set it from
`settings.small_cap_list` membership at the call site.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import structlog
from pydantic import BaseModel, Field

from src.sources.yfinance_src import EpsTrend

logger = structlog.get_logger(__name__)


# Predicate result: (passes, reason).
#   passes=None  → filter skipped (input missing)
#   passes=True  → passes (no reason needed)
#   passes=False → eliminated (reason explains why)
FilterResult = tuple[bool | None, str | None]


class TickerFilterInput(BaseModel):
    """Inputs the eliminating filters need.

    All numeric fields are nullable: a `None` means the data source didn't
    return a value for that ticker yet. The filter that depends on a `None`
    is skipped, not failed.

    `eps_trend` carries the (already-typed) yfinance `EpsTrend` object so
    the filter can derive the % change in mean estimate without needing
    raw DataFrame access — see module docstring for why this replaces
    SPEC's `eps_revisions_up_pct_90d` for now.
    """

    model_config = {"arbitrary_types_allowed": False}

    ticker: str
    volume_30d_avg: float | None = Field(default=None, ge=0)
    insider_net_value_30d: float | None = None  # signed: positive = net buying
    eps_trend: EpsTrend | None = None
    price: float | None = Field(default=None, ge=0)
    sma50_weekly: float | None = Field(default=None, ge=0)
    sma200_weekly: float | None = Field(default=None, ge=0)
    market_cap: float | None = Field(default=None, ge=0)
    small_cap_opt_in: bool = False


# ===== Per-filter predicates =====


DOLLAR_VOLUME_FLOOR_USD: float = 5_000_000.0


def filter_low_dollar_volume(t: TickerFilterInput) -> FilterResult:
    """If 30d-avg **dollar** volume < $5M → eliminate (true liquidity check).

    Was previously `shares_30d_avg < 5,000,000`, which fails on high-priced
    names like MELI / BRK.B that are perfectly liquid in dollar terms. The
    new formula is `volume_30d_avg (shares) × price (close)` per SPEC's
    intent — what we care about is whether we can transact at our position
    size without moving the tape.

    Missing either input → filter skipped (conservative-on-data, same as
    the rest of this module).
    """
    if t.volume_30d_avg is None or t.price is None:
        return None, None
    dollar_volume = t.volume_30d_avg * t.price
    if dollar_volume < DOLLAR_VOLUME_FLOOR_USD:
        return False, (
            f"dollar_volume_30d ${dollar_volume:,.0f} < ${DOLLAR_VOLUME_FLOOR_USD:,.0f} "
            f"(shares_avg {t.volume_30d_avg:,.0f} × price ${t.price:,.2f})"
        )
    return True, None


def filter_insider_mass_selling(t: TickerFilterInput) -> FilterResult:
    if t.insider_net_value_30d is None:
        return None, None
    if t.insider_net_value_30d < -5_000_000:
        return False, (f"insider_net_value_30d ${t.insider_net_value_30d:,.0f} < -$5,000,000")
    return True, None


def filter_eps_estimate_dropping(t: TickerFilterInput) -> FilterResult:
    """If mean EPS estimate dropped >5% in 90d → eliminate (negative momentum).

    Proxy for SPEC §6's `eps_revisions_up_pct_90d < 30` filter. yfinance
    doesn't expose per-analyst counts; we use the % change in consensus
    estimate as a directional signal instead. Missing data → skipped, not
    failed (conservative-on-data — we don't assume the worst).
    """
    if t.eps_trend is None:
        return None, None
    current = t.eps_trend.current_q_estimate
    ago_90 = t.eps_trend.current_q_estimate_90d_ago
    if current is None or ago_90 is None or ago_90 == 0:
        return None, None
    pct_change = (current - ago_90) / abs(ago_90) * 100.0
    if pct_change < -5.0:
        return False, f"EPS estimate dropped {pct_change:.1f}% in 90d"
    return True, None


def filter_weekly_downtrend(t: TickerFilterInput) -> FilterResult:
    if t.price is None or t.sma50_weekly is None or t.sma200_weekly is None:
        return None, None
    if t.price < t.sma200_weekly and t.price < t.sma50_weekly:
        return False, (
            f"weekly downtrend (price {t.price:.2f} < SMA50_weekly "
            f"{t.sma50_weekly:.2f} & SMA200_weekly {t.sma200_weekly:.2f})"
        )
    return True, None


def filter_smallcap(t: TickerFilterInput) -> FilterResult:
    if t.market_cap is None:
        return None, None
    if t.small_cap_opt_in:
        return True, None
    if t.market_cap < 500_000_000:
        return False, (f"market_cap ${t.market_cap:,.0f} < $500,000,000 (no opt-in)")
    return True, None


@dataclass(frozen=True)
class FilterRule:
    name: str
    description: str
    predicate: Callable[[TickerFilterInput], FilterResult]


ELIMINATING_FILTERS: tuple[FilterRule, ...] = (
    FilterRule(
        name="low_dollar_volume_30d",
        description="dollar_volume_30d (shares × close) < $5,000,000",
        predicate=filter_low_dollar_volume,
    ),
    FilterRule(
        name="insider_mass_selling_30d",
        description="insider_net_value_30d < -5,000,000",
        predicate=filter_insider_mass_selling,
    ),
    FilterRule(
        name="eps_estimate_dropping_90d",
        description="mean EPS estimate dropped >5% in 90d (yfinance proxy)",
        predicate=filter_eps_estimate_dropping,
    ),
    FilterRule(
        name="weekly_downtrend",
        description="price < SMA200_weekly AND price < SMA50_weekly",
        predicate=filter_weekly_downtrend,
    ),
    FilterRule(
        name="smallcap_excluded",
        description="market_cap < 500,000,000 (unless small_cap_opt_in)",
        predicate=filter_smallcap,
    ),
)


def apply_filters(
    ticker_data: TickerFilterInput,
) -> tuple[bool, list[str]]:
    """Run all eliminating filters against a single ticker's inputs.

    Returns `(passes, reasons_failed)`:
      - `passes` is `True` iff no filter fired (skipped filters don't count).
      - `reasons_failed` lists the human-readable reasons returned by each
        firing predicate. Empty when `passes` is `True`.

    Filters with missing inputs (predicate → `(None, None)`) are skipped and
    logged via `structlog` at `info` level under the `filter_skipped` event.
    """
    failed: list[str] = []
    skipped: list[str] = []

    for rule in ELIMINATING_FILTERS:
        passes, reason = rule.predicate(ticker_data)
        if passes is None:
            skipped.append(rule.name)
            continue
        if not passes:
            # `reason` should always be set when the predicate fails; fall
            # back to the rule description if a predicate forgets to set it.
            failed.append(reason or rule.description)

    if skipped:
        logger.info(
            "filter_skipped",
            ticker=ticker_data.ticker,
            skipped=skipped,
        )

    passes_all = not failed
    logger.info(
        "filters_evaluated",
        ticker=ticker_data.ticker,
        passes=passes_all,
        failed=failed,
    )
    return passes_all, failed


__all__ = [
    "DOLLAR_VOLUME_FLOOR_USD",
    "ELIMINATING_FILTERS",
    "FilterResult",
    "FilterRule",
    "TickerFilterInput",
    "apply_filters",
    "filter_eps_estimate_dropping",
    "filter_insider_mass_selling",
    "filter_low_dollar_volume",
    "filter_smallcap",
    "filter_weekly_downtrend",
]
