"""Layer 2 — Selection scorer (SPEC §6).

Layer 2 carries 50% of the final decision score. This module starts with the
**smart_money** pillar (weight 0.30 within Layer 2) and the scoring scaffolding
that the remaining pillars (earnings_momentum, analyst_filtered,
sentiment_contrarian, valuation) will plug into next sprint.

### smart_money pillar — 4 signals (SPEC §6)

| Signal                 | Weight | Status                                      |
|------------------------|--------|---------------------------------------------|
| insider_cluster_buying | 0.40   | **Implemented** from `InsiderTransaction[]` |
| 13f_top_funds_delta    | 0.35   | Hardcoded neutral (0) — WhaleWisdom pending |
| 13d_13g_filings        | 0.15   | Hardcoded neutral (0) — SEC EDGAR pending   |
| congressional_buys     | 0.10   | Hardcoded neutral (0) — CapitolTrades pending |

### insider_cluster_buying scoring

SPEC §6 text: *"3+ insiders comprando últimos 90d → +2; 2 insiders → +1;
aislado → 0; selling → -1 o -2"*.

Concretely:

- Count **distinct insiders** (by `insider_name`) with `transaction_type="buy"`
  inside the 90-day window ending at `as_of`.
- 3+ distinct buyers → +2
- 2 distinct buyers → +1
- 1 distinct buyer ("aislado") → 0
- 0 buyers and 0 sellers → 0 (no signal)
- 0 buyers and selling activity → -1 by default, -2 if there are 2+ distinct
  sellers (cluster of selling, the mirror of cluster buying). Mass net-value
  selling (< -$5M / 30d) is already screened by the eliminating filter in
  `src/scoring/filters.py`, so by the time we get here we're scoring the
  residual signal, not the catastrophic case.

Buys and sells **don't net out at the signal level** here: if 3 insiders bought
and 1 sold in the same window, that's still a cluster buy. The aggregator can
add a net-value tiebreaker later if backtesting calls for it.
"""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING

import structlog

from src.config import settings
from src.scoring.base import LayerScore, PillarScore, Signal
from src.scoring.filters import TickerFilterInput, apply_filters
from src.sources.openinsider import InsiderTransaction
from src.sources.yfinance_src import (
    EarningsHistory,
    EpsTrend,
    PriceHistory,
    QuarterlyRevenue,
)

if TYPE_CHECKING:
    from src.sources.openinsider import OpenInsiderSource
    from src.sources.yfinance_src import YFinanceSource

logger = structlog.get_logger(__name__)


# ===== Insider transaction → buy/sell mapping (per OpenInsider trade codes) =====
#
# The canonical `InsiderTransaction` lives in `src/sources/openinsider.py`.
# Its `transaction_type` is the compact code OpenInsider exposes ("P",
# "S", "S-OE", "A", "F", "D", "G" — see source module docstring). For
# scoring we collapse those into the buy / sell families per SPEC §6:
#   - Buy   = open-market purchase ("P")
#   - Sell  = any "S"-prefixed sale ("S", "S-OE")
# Awards / tax-withholding / gifts ("A", "F", "G") are NOT scored as
# either — they're economic non-events for the cluster signal.


def _is_buy(t: InsiderTransaction) -> bool:
    return t.transaction_type == "P"


def _is_sell(t: InsiderTransaction) -> bool:
    return t.transaction_type.startswith("S")


# ===== Signal weights inside the smart_money pillar (SPEC §6) =====

SMART_MONEY_WEIGHTS: dict[str, float] = {
    "insider_cluster_buying": 0.40,
    "13f_top_funds_delta": 0.35,
    "13d_13g_filings": 0.15,
    "congressional_buys": 0.10,
}
assert sum(SMART_MONEY_WEIGHTS.values()) == 1.0, "smart_money signal weights must sum to 1.0"

# Pillar weight within Layer 2 (SPEC §6)
SMART_MONEY_PILLAR_WEIGHT: float = 0.30

INSIDER_LOOKBACK_DAYS: int = 90


# ===== insider_cluster_buying =====


def _insider_cluster_score(
    transactions: list[InsiderTransaction],
    as_of: date,
) -> tuple[float, dict[str, int]]:
    """Return (score, metadata) for the insider_cluster_buying signal.

    Counts distinct insiders within the 90-day lookback ending at `as_of`.
    """
    window_start = as_of - timedelta(days=INSIDER_LOOKBACK_DAYS)
    in_window = [t for t in transactions if window_start <= t.date <= as_of]

    distinct_buyers = {t.insider_name for t in in_window if _is_buy(t)}
    distinct_sellers = {t.insider_name for t in in_window if _is_sell(t)}
    n_buyers = len(distinct_buyers)
    n_sellers = len(distinct_sellers)

    if n_buyers >= 3:
        score = 2.0
    elif n_buyers == 2:
        score = 1.0
    elif n_buyers == 1:
        score = 0.0
    elif n_sellers >= 2:
        score = -2.0
    elif n_sellers >= 1:
        score = -1.0
    else:
        score = 0.0

    metadata = {
        "distinct_buyers": n_buyers,
        "distinct_sellers": n_sellers,
        "transactions_in_window": len(in_window),
    }
    return score, metadata


def _build_signal(
    name: str,
    value: float,
    score: float,
    weight: float,
    source: str,
    timestamp: datetime,
    metadata: dict[str, object] | None = None,
) -> Signal:
    return Signal(
        name=name,
        value=value,
        score=score,
        weight=weight,
        source=source,
        timestamp=timestamp,
        metadata=metadata or {},
    )


# ===== Pillar scorer =====


def score_smart_money(
    ticker: str,
    insider_transactions: list[InsiderTransaction],
    as_of: datetime,
) -> PillarScore:
    """Compute the smart_money `PillarScore` for one ticker.

    Only `insider_cluster_buying` is computed from real data. The remaining
    three signals are emitted as neutral (`score=0`) placeholders with a
    metadata flag (`pending=True`) so the scoring pipeline can render them as
    "not yet wired" without changing the pillar's interface.
    """
    cluster_score, cluster_meta = _insider_cluster_score(insider_transactions, as_of.date())

    insider_signal = _build_signal(
        name="insider_cluster_buying",
        value=float(cluster_meta["distinct_buyers"]),
        score=cluster_score,
        weight=SMART_MONEY_WEIGHTS["insider_cluster_buying"],
        source="openinsider",
        timestamp=as_of,
        metadata={**cluster_meta, "lookback_days": INSIDER_LOOKBACK_DAYS},
    )

    placeholders = [
        _build_signal(
            name="13f_top_funds_delta",
            value=0.0,
            score=0.0,
            weight=SMART_MONEY_WEIGHTS["13f_top_funds_delta"],
            source="whalewisdom",
            timestamp=as_of,
            metadata={"pending": True},
        ),
        _build_signal(
            name="13d_13g_filings",
            value=0.0,
            score=0.0,
            weight=SMART_MONEY_WEIGHTS["13d_13g_filings"],
            source="sec_edgar",
            timestamp=as_of,
            metadata={"pending": True},
        ),
        _build_signal(
            name="congressional_buys",
            value=0.0,
            score=0.0,
            weight=SMART_MONEY_WEIGHTS["congressional_buys"],
            source="capitoltrades",
            timestamp=as_of,
            metadata={"pending": True},
        ),
    ]

    signals = [insider_signal, *placeholders]
    pillar_score = sum(s.score * s.weight for s in signals)
    # Clamp tiny float drift to satisfy Pydantic's [-2, 2] bound.
    pillar_score = max(-2.0, min(2.0, pillar_score))

    logger.info(
        "smart_money_scored",
        ticker=ticker,
        pillar_score=pillar_score,
        insider_score=cluster_score,
        **cluster_meta,
    )

    return PillarScore(
        pillar="smart_money",
        score=pillar_score,
        weight=SMART_MONEY_PILLAR_WEIGHT,
        signals=signals,
    )


# =====================================================================
# earnings_momentum pillar (SPEC §6) — weight 0.30 inside Layer 2
# =====================================================================
#
# 3 signals (SPEC §6):
#   eps_revisions_pct_90d   0.50   yfinance Ticker.eps_trend
#   earnings_surprise_last_q 0.30  yfinance Ticker.earnings_history
#   sales_growth_yoy        0.20   yfinance Ticker.quarterly_financials
#
# Practical notes vs. SPEC text:
#
# - SPEC describes eps_revisions as "% de analistas revisando estimates al
#   alza". yfinance's `eps_trend` reports the consensus EPS at 5 timestamps
#   (current / 7d / 30d / 60d / 90d ago) — not per-analyst counts. We score
#   the % change of the current-quarter consensus instead. Thresholds are
#   calibrated to typical EPS revision magnitudes (5% is already a strong
#   revision); if backtesting demands a true "% of analysts" proxy we'll
#   swap in yfinance's `eps_revisions` (or FMP) in the next iteration.
#
# - SPEC describes earnings_surprise_last_q as "Beat >5% Y guidance raised".
#   yfinance exposes no clean "guidance raised" flag, so we simplify to
#   magnitude of surprise only (per the user fallback).
#
# ETFs (SPY, XLE) have no per-name earnings — the pillar is skipped and
# returns weight=0 so the Layer-2 aggregator can renormalize the other
# pillars cleanly (next sprint).

EARNINGS_MOMENTUM_WEIGHTS: dict[str, float] = {
    "eps_revisions_pct_90d": 0.50,
    "earnings_surprise_last_q": 0.30,
    "sales_growth_yoy": 0.20,
}
assert sum(EARNINGS_MOMENTUM_WEIGHTS.values()) == 1.0, (
    "earnings_momentum signal weights must sum to 1.0"
)

EARNINGS_MOMENTUM_PILLAR_WEIGHT: float = 0.30


def _eps_revisions_score(trend: EpsTrend) -> tuple[float, float | None, dict[str, object]]:
    """Return (score, pct_change, metadata) for the eps_revisions_pct_90d signal."""
    current = trend.current_q_estimate
    ago_90 = trend.current_q_estimate_90d_ago

    if current is None or ago_90 is None or ago_90 == 0:
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "reason": "yfinance eps_trend missing current or 90d-ago value",
            },
        )

    pct = (current - ago_90) / abs(ago_90)
    if pct >= 0.05:
        score = 2.0
    elif pct >= 0.02:
        score = 1.0
    elif pct > -0.02:
        score = 0.0
    elif pct > -0.05:
        score = -1.0
    else:
        score = -2.0

    return (
        score,
        pct,
        {
            "current_q_estimate": current,
            "current_q_estimate_90d_ago": ago_90,
            "pct_change": pct,
        },
    )


def _earnings_surprise_score(
    history: EarningsHistory,
) -> tuple[float, float | None, dict[str, object]]:
    """Return (score, surprise_pct, metadata) for earnings_surprise_last_q."""
    latest = history.latest
    if latest is None or latest.surprise_pct is None:
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "reason": "yfinance earnings_history empty or no surprise_pct",
            },
        )

    sp = latest.surprise_pct
    if sp >= 5.0:
        score = 2.0
    elif sp >= 1.0:
        score = 1.0
    elif sp > -1.0:
        score = 0.0
    elif sp > -5.0:
        score = -1.0
    else:
        score = -2.0

    return (
        score,
        sp,
        {
            "quarter_date": latest.quarter_date.isoformat(),
            "eps_actual": latest.eps_actual,
            "eps_estimate": latest.eps_estimate,
            "surprise_pct": sp,
            "guidance_check_skipped": True,
        },
    )


def _sales_growth_score(
    revenue: QuarterlyRevenue,
) -> tuple[float, float | None, dict[str, object]]:
    """Return (score, yoy_pct, metadata) for sales_growth_yoy."""
    yoy = revenue.yoy_growth_pct
    if yoy is None:
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "reason": "fewer than 5 quarters of revenue history",
                "quarters_available": len(revenue.quarters),
            },
        )

    if yoy > 20.0:
        score = 2.0
    elif yoy > 10.0:
        score = 1.0
    elif yoy >= 0.0:
        score = 0.0
    elif yoy >= -10.0:
        score = -1.0
    else:
        score = -2.0

    latest_q, latest_v = revenue.quarters[0]
    ago_q, ago_v = revenue.quarters[4]
    return (
        score,
        yoy,
        {
            "latest_quarter": latest_q.isoformat(),
            "latest_revenue": latest_v,
            "year_ago_quarter": ago_q.isoformat(),
            "year_ago_revenue": ago_v,
            "yoy_pct": yoy,
        },
    )


def _etf_skip_pillar(ticker: str) -> PillarScore:
    """ETFs (SPY, XLE) skip earnings entirely (no per-name earnings exist)."""
    return PillarScore(
        pillar="earnings_momentum",
        score=0.0,
        weight=0.0,
        signals=[],
        metadata={
            "skipped": True,
            "reason": f"ETF ({ticker.upper()}) — earnings pillar skipped",
        },
    )


def score_earnings_momentum(
    ticker: str,
    eps_trend: EpsTrend,
    earnings_history: EarningsHistory,
    quarterly_revenue: QuarterlyRevenue,
    as_of: datetime,
) -> PillarScore:
    """Compute the earnings_momentum `PillarScore` for one ticker.

    ETFs short-circuit (score=0, weight=0) so the Layer-2 aggregator can
    renormalize the other pillars without this one polluting the average.

    Each signal degrades gracefully: missing yfinance data → score=0 + a
    `missing_data` flag in `Signal.metadata`. The pillar never raises.
    """
    if ticker.upper() in {t.upper() for t in settings.etf_list}:
        logger.info("earnings_momentum_etf_skip", ticker=ticker.upper())
        return _etf_skip_pillar(ticker)

    eps_score, eps_pct, eps_meta = _eps_revisions_score(eps_trend)
    surprise_score, surprise_pct, surprise_meta = _earnings_surprise_score(earnings_history)
    sales_score, sales_pct, sales_meta = _sales_growth_score(quarterly_revenue)

    signals = [
        _build_signal(
            name="eps_revisions_pct_90d",
            value=float(eps_pct) if eps_pct is not None else 0.0,
            score=eps_score,
            weight=EARNINGS_MOMENTUM_WEIGHTS["eps_revisions_pct_90d"],
            source="yfinance:eps_trend",
            timestamp=as_of,
            metadata=eps_meta,
        ),
        _build_signal(
            name="earnings_surprise_last_q",
            value=float(surprise_pct) if surprise_pct is not None else 0.0,
            score=surprise_score,
            weight=EARNINGS_MOMENTUM_WEIGHTS["earnings_surprise_last_q"],
            source="yfinance:earnings_history",
            timestamp=as_of,
            metadata=surprise_meta,
        ),
        _build_signal(
            name="sales_growth_yoy",
            value=float(sales_pct) if sales_pct is not None else 0.0,
            score=sales_score,
            weight=EARNINGS_MOMENTUM_WEIGHTS["sales_growth_yoy"],
            source="yfinance:quarterly_financials",
            timestamp=as_of,
            metadata=sales_meta,
        ),
    ]

    pillar_score = sum(s.score * s.weight for s in signals)
    pillar_score = max(-2.0, min(2.0, pillar_score))

    logger.info(
        "earnings_momentum_scored",
        ticker=ticker.upper(),
        pillar_score=pillar_score,
        eps_score=eps_score,
        surprise_score=surprise_score,
        sales_score=sales_score,
    )

    return PillarScore(
        pillar="earnings_momentum",
        score=pillar_score,
        weight=EARNINGS_MOMENTUM_PILLAR_WEIGHT,
        signals=signals,
    )


# =====================================================================
# Stub pillars (SPEC §6) — declarative, NOT renormalized
# =====================================================================
#
# SPEC §6 specifies 5 Layer-2 pillars; we currently have 2 implemented
# (smart_money, earnings_momentum). The remaining 3 are emitted as
# declarative stubs so:
#
# 1. `LayerScore.pillars` always has shape `len(pillars) == 5` for active
#    (non-ETF, non-eliminated) tickers — downstream consumers don't have
#    to branch on partial coverage.
# 2. The aggregator does **not** renormalize weights when stubs are
#    present. A stub contributes `score=0 * weight` to the weighted sum,
#    so partial coverage shows up honestly as a muted layer score. This is
#    deliberate (per user direction) — we want LayerScore to reflect data
#    coverage, not a confidence-laundered "looks good" number.
#
# Each stub's metadata documents the gating data source it's waiting on.

ANALYST_FILTERED_PILLAR_WEIGHT: float = 0.15
SENTIMENT_CONTRARIAN_PILLAR_WEIGHT: float = 0.15
VALUATION_PILLAR_WEIGHT: float = 0.10


def compute_analyst_filtered(ticker: str) -> PillarScore:
    """Stub for the analyst_filtered pillar (SPEC §6).

    Waiting on per-analyst hit-rate tracking history — see SPEC §6:
    "Solo analistas con hit_rate >55%". yfinance doesn't expose recommender
    identities, so this needs a separate ingestion job (TipRanks scrape or
    FMP analyst_estimates with the analyst-id field) plus 12-18 months of
    forward-return tracking before we can score it.
    """
    return PillarScore(
        pillar="analyst_filtered",
        score=0.0,
        weight=ANALYST_FILTERED_PILLAR_WEIGHT,
        signals=[],
        metadata={
            "status": "stub",
            "reason": "requires accuracy tracking history, post-MVP",
        },
    )


def compute_sentiment_contrarian(ticker: str) -> PillarScore:
    """Stub for the sentiment_contrarian pillar (SPEC §6).

    Needs Google Trends + put/call ratio time series + retail-sentiment
    indicators (AAII survey, social-media bullishness). Not blocked on a
    single source but on the orchestration to assemble + normalize them.
    """
    return PillarScore(
        pillar="sentiment_contrarian",
        score=0.0,
        weight=SENTIMENT_CONTRARIAN_PILLAR_WEIGHT,
        signals=[],
        metadata={
            "status": "stub",
            "reason": "requires Google Trends + put/call + AAII ingestion, post-MVP",
        },
    )


def compute_valuation(ticker: str) -> PillarScore:
    """Stub for the valuation pillar (SPEC §6).

    Needs sector-relative P/E, EV/EBITDA, and historical-z-score context.
    yfinance exposes ratios via `Ticker.info` but the sector medians /
    historical bands need separate caching. Deferred to keep the MVP lean.
    """
    return PillarScore(
        pillar="valuation",
        score=0.0,
        weight=VALUATION_PILLAR_WEIGHT,
        signals=[],
        metadata={
            "status": "stub",
            "reason": "requires sector-relative ratios + historical bands, post-MVP",
        },
    )


# =====================================================================
# Layer 2 aggregator (SPEC §6)
# =====================================================================
#
# Order is intentional and *strict*:
#   1. ETF bypass    — ETFs have no per-name fundamentals, Layer 2 is N/A.
#   2. Filters first — eliminated tickers short-circuit at score=-3.
#   3. Pillars in parallel — only paid for if filters pass.
#   4. Weighted sum WITHOUT renormalization — stubs mute the layer
#      honestly.

LAYER2_WEIGHT_IN_TOTAL: float = 0.50
LAYER2_ELIMINATED_SENTINEL: float = -3.0
LAYER2_INSIDER_LOOKBACK_30D: int = 30


def _bypass_etf(
    ticker: str, as_of: datetime
) -> LayerScore:
    """ETFs (SPY, XLE) have no per-name fundamentals — Layer 2 doesn't apply."""
    return LayerScore(
        layer="selection",
        score=0.0,
        weight=LAYER2_WEIGHT_IN_TOTAL,
        pillars=[],
        computed_at=as_of,
        metadata={
            "etf_bypass": True,
            "reason": (
                "ETF - Layer 2 bypassed, decision guided by macro + technical"
            ),
            "ticker": ticker.upper(),
        },
    )


def _eliminated(
    ticker: str, reasons: list[str], as_of: datetime
) -> LayerScore:
    """Filter-eliminated ticker → sentinel -3 score (SPEC §6)."""
    return LayerScore(
        layer="selection",
        score=LAYER2_ELIMINATED_SENTINEL,
        weight=LAYER2_WEIGHT_IN_TOTAL,
        pillars=[],
        computed_at=as_of,
        metadata={
            "eliminated": True,
            "reasons": reasons,
            "ticker": ticker.upper(),
        },
    )


def _avg_volume_30d(history: PriceHistory) -> float | None:
    """Average daily volume over the last min(30, len(points)) sessions."""
    if not history.points:
        return None
    tail = history.points[-30:]
    vols = [p.volume for p in tail if p.volume > 0]
    return sum(vols) / len(vols) if vols else None


def _sma_weekly(history: PriceHistory, n: int) -> float | None:
    """Simple moving average over the last `n` weekly closes."""
    closes = [p.close for p in history.points if not math.isnan(p.close)]
    if len(closes) < n:
        return None
    return sum(closes[-n:]) / float(n)


def _insider_net_value_30d(
    transactions: list[InsiderTransaction], as_of: date
) -> float:
    """Net insider $-flow in the last 30d (buys positive, sells negative).

    `value_usd` is already signed by the OpenInsider parser, so the net
    flow is just the sum across the window for the trade types that
    actually move money (buys/sells — awards and tax events are skipped).
    """
    window_start = as_of - timedelta(days=LAYER2_INSIDER_LOOKBACK_30D)
    return sum(
        t.value_usd
        for t in transactions
        if window_start <= t.date <= as_of and (_is_buy(t) or _is_sell(t))
    )


async def _build_filter_input(
    ticker: str,
    yfin: YFinanceSource,
    openinsider: OpenInsiderSource,
    market_cap_override: float | None,
) -> tuple[TickerFilterInput, list[InsiderTransaction], EpsTrend]:
    """Fetch everything the eliminating filters need (SPEC §6).

    Returns the populated `TickerFilterInput`, the 90-day insider
    transaction list (re-used by `score_smart_money` so we only hit
    OpenInsider once), and the `EpsTrend` object (re-used by
    `score_earnings_momentum` for the same reason).

    `eps_trend` is fetched here — *before* filters run — because filter #3
    (`eps_estimate_dropping_90d`) needs it. For eliminated tickers this is
    one extra yfinance call we'd otherwise skip, but it's amortized: the
    earnings pillar would have to fetch it anyway for tickers that pass.
    """
    daily_task = yfin.fetch_history(ticker, period="2mo", interval="1d")
    weekly_task = yfin.fetch_history(ticker, period="5y", interval="1wk")
    info_task = yfin.fetch_company_info(ticker)
    eps_trend_task = yfin.fetch_eps_trend(ticker)
    insider_task = openinsider.fetch_recent_transactions(
        ticker, lookback_days=INSIDER_LOOKBACK_DAYS
    )

    daily, weekly, info, eps_trend, transactions = await asyncio.gather(
        daily_task, weekly_task, info_task, eps_trend_task, insider_task
    )

    market_cap = market_cap_override
    if market_cap is None and info.market_cap is not None:
        market_cap = float(info.market_cap)

    small_cap_opt_in = ticker.upper() in {t.upper() for t in settings.small_cap_list}

    inputs = TickerFilterInput(
        ticker=ticker,
        volume_30d_avg=_avg_volume_30d(daily),
        insider_net_value_30d=(
            _insider_net_value_30d(transactions, datetime.now(UTC).date())
            if transactions
            else 0.0
        ),
        eps_trend=eps_trend,
        price=daily.latest_close,
        sma50_weekly=_sma_weekly(weekly, 50),
        sma200_weekly=_sma_weekly(weekly, 200),
        market_cap=market_cap,
        small_cap_opt_in=small_cap_opt_in,
    )
    return inputs, transactions, eps_trend


async def compute_layer2(
    ticker: str,
    *,
    yfin: YFinanceSource,
    openinsider: OpenInsiderSource,
    market_cap: float | None = None,
    as_of: datetime | None = None,
) -> LayerScore:
    """End-to-end Layer 2: filters → 5 pillars → weighted aggregate.

    Order (strict):
      1. ETF bypass (SPY, XLE) — return immediately, no fetching.
      2. Build filter inputs and run `apply_filters`. If eliminated,
         return `score=-3.0` with `metadata.reasons` — no pillar work.
      3. Fetch earnings_momentum inputs in parallel.
      4. Score 5 pillars: 2 from real data, 3 stubs.
      5. Weighted average using SPEC §6 weights as-is (no renormalization;
         stubs mute the layer honestly).
    """
    normalized = ticker.upper()
    ts = as_of or datetime.now(UTC)

    logger.info("layer2_compute_start", ticker=normalized)

    if normalized in {t.upper() for t in settings.etf_list}:
        logger.info("layer2_etf_bypass", ticker=normalized)
        return _bypass_etf(normalized, ts)

    filter_input, transactions_90d, eps_trend = await _build_filter_input(
        normalized, yfin, openinsider, market_cap
    )
    passes, reasons = apply_filters(filter_input)
    if not passes:
        logger.info("layer2_filters_failed", ticker=normalized, reasons=reasons)
        return _eliminated(normalized, reasons, ts)

    logger.info("layer2_filters_passed", ticker=normalized)

    # eps_trend was already fetched inside `_build_filter_input` (filter 3
    # needs it). Only the remaining two earnings inputs go out now.
    earnings_history_task = yfin.fetch_earnings_history(normalized)
    quarterly_revenue_task = yfin.fetch_quarterly_revenue(normalized)
    earnings_history, quarterly_revenue = await asyncio.gather(
        earnings_history_task, quarterly_revenue_task
    )

    smart_money = score_smart_money(normalized, transactions_90d, ts)
    earnings = score_earnings_momentum(
        normalized, eps_trend, earnings_history, quarterly_revenue, ts
    )
    analyst = compute_analyst_filtered(normalized)
    sentiment = compute_sentiment_contrarian(normalized)
    valuation = compute_valuation(normalized)

    pillars = [smart_money, earnings, analyst, sentiment, valuation]
    weighted = sum(p.score * p.weight for p in pillars)
    # Clamp tiny float drift to the LayerScore bound.
    weighted = max(-2.0, min(2.0, weighted))

    active = sum(1 for p in pillars if p.metadata.get("status") != "stub")
    stubbed = len(pillars) - active
    logger.info(
        "layer2_compute_done",
        ticker=normalized,
        score=weighted,
        pillars_active=active,
        pillars_stubbed=stubbed,
    )

    return LayerScore(
        layer="selection",
        score=weighted,
        weight=LAYER2_WEIGHT_IN_TOTAL,
        pillars=pillars,
        computed_at=ts,
        metadata={
            "pillars_active": active,
            "pillars_stubbed": stubbed,
        },
    )


__all__ = [
    "ANALYST_FILTERED_PILLAR_WEIGHT",
    "EARNINGS_MOMENTUM_PILLAR_WEIGHT",
    "EARNINGS_MOMENTUM_WEIGHTS",
    "INSIDER_LOOKBACK_DAYS",
    "InsiderTransaction",
    "LAYER2_ELIMINATED_SENTINEL",
    "LAYER2_WEIGHT_IN_TOTAL",
    "SENTIMENT_CONTRARIAN_PILLAR_WEIGHT",
    "SMART_MONEY_PILLAR_WEIGHT",
    "SMART_MONEY_WEIGHTS",
    "VALUATION_PILLAR_WEIGHT",
    "compute_analyst_filtered",
    "compute_layer2",
    "compute_sentiment_contrarian",
    "compute_valuation",
    "score_earnings_momentum",
    "score_smart_money",
]
