"""Layer 2 — Selection scorer (SPEC §6).

Layer 2 carries 50% of the final decision score. This module starts with the
**smart_money** pillar (weight 0.30 within Layer 2) and the scoring scaffolding
that the remaining pillars (earnings_momentum, analyst_filtered,
sentiment_contrarian, valuation) will plug into next sprint.

### smart_money pillar — 4 signals (SPEC §6)

| Signal                 | Weight | Status                                      |
|------------------------|--------|---------------------------------------------|
| insider_cluster_buying | 0.40   | **Implemented** from `InsiderTransaction[]` |
| 13f_top_funds_delta    | 0.35   | Stub (0) — needs WhaleWisdom / 13F CUSIP map |
| 13d_13g_filings        | 0.15   | **Implemented** from SEC EDGAR (`Sec13DResult`) |
| congressional_buys     | 0.10   | Stub (0) — needs CapitolTrades scraping     |

When `filings_13d_13g` is not supplied, `13d_13g_filings` falls back to a
neutral pending placeholder (interface unchanged). The two remaining stubs
contribute `score=0 * weight` — honest muting, no renormalization.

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
from src.sources.base import SourceError
from src.sources.google_trends import TrendSeries
from src.sources.openinsider import InsiderTransaction
from src.sources.sec_edgar import Sec13DResult
from src.sources.yfinance_src import (
    EarningsHistory,
    EpsTrend,
    PriceHistory,
    QuarterlyRevenue,
    ShortInterest,
    ValuationInfo,
)

if TYPE_CHECKING:
    from src.backtest.weights_config import WeightsConfig
    from src.sources.fred import FredSource
    from src.sources.google_trends import GoogleTrendsSource
    from src.sources.openinsider import OpenInsiderSource
    from src.sources.sec_edgar import SecEdgarSource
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


# ===== 13d_13g_filings =====


def _13d_13g_score(result: Sec13DResult | None) -> tuple[float, dict[str, object]]:
    """Score the `13d_13g_filings` signal from recent SC 13D/13G filings.

    Contrarian/smart-money direction: a *new* >5% beneficial-ownership filing
    is bullish accumulation. We can't tell increases from exits without parsing
    the document, so we never score negative — amendments score mildly positive.

      - new SC 13D (activist stake)        → +2
      - new SC 13G (passive >5% holder)    → +1
      - only "/A" amendments in window     → +0.5
      - none / unmapped / not wired        → 0
    """
    if result is None:
        return 0.0, {"pending": True}
    if result.unmapped:
        return 0.0, {"missing_data": True, "reason": "ticker not in SEC company_tickers map"}

    if result.has_original_13d:
        score = 2.0
    elif result.has_original_13g:
        score = 1.0
    elif result.has_any:
        score = 0.5
    else:
        score = 0.0

    meta: dict[str, object] = {
        "filings_count": len(result.filings),
        "has_original_13d": result.has_original_13d,
        "has_original_13g": result.has_original_13g,
        "forms": [f.form for f in result.filings],
        "cik": result.cik,
    }
    return score, meta


# ===== Pillar scorer =====


def score_smart_money(
    ticker: str,
    insider_transactions: list[InsiderTransaction],
    as_of: datetime,
    filings_13d_13g: Sec13DResult | None = None,
) -> PillarScore:
    """Compute the smart_money `PillarScore` for one ticker.

    `insider_cluster_buying` and (when `filings_13d_13g` is supplied)
    `13d_13g_filings` are scored from real data. The remaining two signals
    (`13f_top_funds_delta`, `congressional_buys`) stay as neutral (`score=0`)
    placeholders with `pending=True` — they need paid / scraped sources
    (WhaleWisdom, CapitolTrades) not yet wired. When `filings_13d_13g` is
    `None` the 13D/13G signal also renders as a pending placeholder, so the
    pillar interface is unchanged for callers that don't pass SEC data.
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

    sec_score, sec_meta = _13d_13g_score(filings_13d_13g)
    sec_filings_count = len(filings_13d_13g.filings) if filings_13d_13g is not None else 0
    sec_signal = _build_signal(
        name="13d_13g_filings",
        value=float(sec_filings_count),
        score=sec_score,
        weight=SMART_MONEY_WEIGHTS["13d_13g_filings"],
        source="sec_edgar",
        timestamp=as_of,
        metadata=sec_meta,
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
            name="congressional_buys",
            value=0.0,
            score=0.0,
            weight=SMART_MONEY_WEIGHTS["congressional_buys"],
            source="capitoltrades",
            timestamp=as_of,
            metadata={"pending": True},
        ),
    ]

    signals = [insider_signal, sec_signal, *placeholders]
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


# =====================================================================
# sentiment_contrarian pillar (SPEC §6) — weight 0.15 inside Layer 2
# =====================================================================
#
# 4 signals (SPEC §6). The fourth (social_sentiment_zscore, Reddit/X) is
# left as an explicit stub — its weight is held at 0.0 so the three real
# signals re-normalize cleanly.
#
# | Signal                  | Weight | Notes                              |
# |-------------------------|--------|------------------------------------|
# | google_trends_extreme   | 0.40   | pytrends — 52-week percentile      |
# | short_interest_dynamics | 0.45   | yfinance .info + insider context   |
# | put_call_ratio          | 0.15   | yfinance options chain (nearest)   |
# | social_sentiment_zscore | 0.00   | stub — Reddit/X integration post-MVP |
#
# The base direction is *contrarian*: extreme bullish positioning
# (retail-heavy Google Trends, very low put/call ratio = call-buying
# euphoria) is bearish; extreme bearish positioning is bullish. The one
# non-contrarian inversion is the squeeze setup in `short_interest_dynamics`
# — high short-interest combined with insider buying is bullish (smart
# money is taking the other side of an exposed crowd).

SENTIMENT_CONTRARIAN_WEIGHTS: dict[str, float] = {
    "google_trends_extreme": 0.40,
    "short_interest_dynamics": 0.45,
    "put_call_ratio": 0.15,
    "social_sentiment_zscore": 0.00,
}
assert abs(sum(SENTIMENT_CONTRARIAN_WEIGHTS.values()) - 1.0) < 1e-9, (
    "sentiment_contrarian signal weights must sum to 1.0"
)


def _google_trends_score(
    trend: TrendSeries | None,
) -> tuple[float, float | None, dict[str, object]]:
    """Score `google_trends_extreme` from a 52-week percentile rank.

    Returns (score, latest_pct_or_None, metadata). Contrarian:
      >85 → -2 ; 70–85 → -1 ; 30–70 → 0 ; 15–30 → +1 ; <15 → +2.
    """
    if trend is None:
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "google_trends_unavailable": True,
                "reason": "google_trends fetch failed after retries",
            },
        )
    pct = trend.latest_percentile
    if pct is None:
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "reason": "insufficient google_trends history for percentile",
                "values_count": len(trend.weekly_values),
            },
        )
    if pct > 85.0:
        score = -2.0
    elif pct > 70.0:
        score = -1.0
    elif pct >= 30.0:
        score = 0.0
    elif pct >= 15.0:
        score = 1.0
    else:
        score = 2.0

    return (
        score,
        pct,
        {
            "percentile_52w": pct,
            "latest_value": trend.latest,
            "keyword": trend.keyword,
            "weeks_in_window": len(trend.weekly_values),
        },
    )


def _short_interest_score(
    short: ShortInterest,
    has_insider_buying: bool,
) -> tuple[float, float | None, dict[str, object]]:
    """Score `short_interest_dynamics`.

    SPEC §6 logic (combined with smart_money context):
      - SI > 15% float AND insider buying → +2 (squeeze setup)
      - SI > 15% float, no insider buying → -1
      - 5–15% → 0 (normal)
      - <5% → 0 (no actionable signal)
    """
    if short.short_percent_of_float is None:
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "reason": "yfinance shortPercentOfFloat missing",
            },
        )

    pct_float = short.short_percent_of_float * 100.0  # 0.12 → 12 (%)
    if pct_float > 15.0 and has_insider_buying:
        score = 2.0
        rationale = "squeeze_setup_high_short_plus_insider_buying"
    elif pct_float > 15.0:
        score = -1.0
        rationale = "high_short_no_insider_support"
    elif pct_float >= 5.0:
        score = 0.0
        rationale = "moderate_short_neutral"
    else:
        score = 0.0
        rationale = "low_short_no_signal"

    return (
        score,
        pct_float,
        {
            "short_percent_of_float_pct": pct_float,
            "shares_short": short.shares_short,
            "days_to_cover": short.short_ratio,
            "has_insider_buying_90d": has_insider_buying,
            "rationale": rationale,
        },
    )


def _put_call_score(
    ratio: float | None,
) -> tuple[float, float | None, dict[str, object]]:
    """Score `put_call_ratio` (volume, nearest expiry).

    Contrarian:
      >1.5 → +1 (fear extreme — buy the fear)
      0.8–1.5 → 0 (normal)
      0.5–0.8 → 0
      <0.5 → -1 (call-buying euphoria — fade it)
    """
    if ratio is None:
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "reason": "no options chain volume available",
            },
        )
    if ratio > 1.5:
        score = 1.0
    elif ratio < 0.5:
        score = -1.0
    else:
        score = 0.0
    return score, ratio, {"put_call_volume_ratio": ratio}


def _has_insider_buying(transactions: list[InsiderTransaction], as_of: date) -> bool:
    """Any distinct insider purchase ('P') inside the last 90 days?"""
    window_start = as_of - timedelta(days=INSIDER_LOOKBACK_DAYS)
    return any(window_start <= t.date <= as_of and _is_buy(t) for t in transactions)


def _etf_skip_pillar_generic(pillar_name: str, ticker: str, weight: float) -> PillarScore:
    """ETF defense: any per-name fundamental pillar returns 0/0 for ETFs."""
    return PillarScore(
        pillar=pillar_name,
        score=0.0,
        weight=0.0,
        signals=[],
        metadata={
            "skipped": True,
            "reason": f"ETF ({ticker.upper()}) — {pillar_name} pillar skipped",
            "nominal_weight": weight,
        },
    )


def compute_sentiment_contrarian(
    ticker: str,
    *,
    trend: TrendSeries | None,
    short_interest: ShortInterest,
    put_call_ratio: float | None,
    insider_transactions: list[InsiderTransaction],
    as_of: datetime,
) -> PillarScore:
    """Compute the sentiment_contrarian `PillarScore` for one ticker (SPEC §6).

    `trend=None` means the pytrends fetch failed (post-retry) — the
    google_trends_extreme signal degrades to score=0 with a
    `google_trends_unavailable` metadata flag.

    `insider_transactions` is the SAME 90d list the smart_money pillar
    consumes — passed in so we don't double-fetch from OpenInsider. We
    only need it for the squeeze-setup detection in short_interest.

    ETFs (SPY, XLE) return score=0, weight=0 (the aggregator already
    bypasses Layer 2 for ETFs before reaching here; this is defensive).
    """
    if ticker.upper() in {t.upper() for t in settings.etf_list}:
        logger.info("sentiment_contrarian_etf_skip", ticker=ticker.upper())
        return _etf_skip_pillar_generic(
            "sentiment_contrarian", ticker, SENTIMENT_CONTRARIAN_PILLAR_WEIGHT
        )

    gt_score, gt_value, gt_meta = _google_trends_score(trend)
    si_score, si_value, si_meta = _short_interest_score(
        short_interest,
        has_insider_buying=_has_insider_buying(insider_transactions, as_of.date()),
    )
    pc_score, pc_value, pc_meta = _put_call_score(put_call_ratio)

    signals = [
        _build_signal(
            name="google_trends_extreme",
            value=float(gt_value) if gt_value is not None else 0.0,
            score=gt_score,
            weight=SENTIMENT_CONTRARIAN_WEIGHTS["google_trends_extreme"],
            source="pytrends",
            timestamp=as_of,
            metadata=gt_meta,
        ),
        _build_signal(
            name="short_interest_dynamics",
            value=float(si_value) if si_value is not None else 0.0,
            score=si_score,
            weight=SENTIMENT_CONTRARIAN_WEIGHTS["short_interest_dynamics"],
            source="yfinance:info",
            timestamp=as_of,
            metadata=si_meta,
        ),
        _build_signal(
            name="put_call_ratio",
            value=float(pc_value) if pc_value is not None else 0.0,
            score=pc_score,
            weight=SENTIMENT_CONTRARIAN_WEIGHTS["put_call_ratio"],
            source="yfinance:option_chain",
            timestamp=as_of,
            metadata=pc_meta,
        ),
        _build_signal(
            name="social_sentiment_zscore",
            value=0.0,
            score=0.0,
            weight=SENTIMENT_CONTRARIAN_WEIGHTS["social_sentiment_zscore"],
            source="reddit/x_pending",
            timestamp=as_of,
            metadata={
                "pending": True,
                "reason": "requires Reddit/X API integration, post-MVP",
            },
        ),
    ]

    pillar_score = sum(s.score * s.weight for s in signals)
    pillar_score = max(-2.0, min(2.0, pillar_score))

    logger.info(
        "sentiment_contrarian_scored",
        ticker=ticker.upper(),
        pillar_score=pillar_score,
        google_trends_score=gt_score,
        short_interest_score=si_score,
        put_call_score=pc_score,
    )

    return PillarScore(
        pillar="sentiment_contrarian",
        score=pillar_score,
        weight=SENTIMENT_CONTRARIAN_PILLAR_WEIGHT,
        signals=signals,
    )


# =====================================================================
# valuation pillar (SPEC §6) — weight 0.10 inside Layer 2
# =====================================================================
#
# 3 signals (SPEC §6, MVP simplification):
#
# | Signal               | Weight | Source                          |
# |----------------------|--------|---------------------------------|
# | pe_vs_own_historical | 0.40   | yfinance forwardPE / trailingPE |
# | fcf_yield_vs_10y     | 0.35   | yfinance FCF + FRED DGS10       |
# | peg_ratio            | 0.25   | yfinance trailingPegRatio       |
#
# pe_vs_own_historical: MVP uses `forwardPE / trailingPE` as a proxy for
# the market's growth expectation. Values <1 mean analysts expect EPS to
# grow (forward earnings higher than trailing); >1 means downgrades baked
# in. Migrate to a true 5y-historical P/E z-score when we can keep that
# series ourselves.

VALUATION_WEIGHTS: dict[str, float] = {
    "pe_vs_own_historical": 0.40,
    "fcf_yield_vs_10y": 0.35,
    "peg_ratio": 0.25,
}
assert abs(sum(VALUATION_WEIGHTS.values()) - 1.0) < 1e-9, "valuation signal weights must sum to 1.0"


def _pe_vs_own_historical_score(
    info: ValuationInfo,
) -> tuple[float, float | None, dict[str, object]]:
    """`forwardPE / trailingPE` ratio as growth-expectation proxy."""
    if info.trailing_pe is None or info.forward_pe is None or info.trailing_pe <= 0:
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "reason": "pe_not_meaningful (negative or missing earnings)",
                "trailing_pe": info.trailing_pe,
                "forward_pe": info.forward_pe,
            },
        )
    ratio = info.forward_pe / info.trailing_pe
    if ratio < 0.85:
        score = 1.0
    elif ratio < 1.15:
        score = 0.0
    elif ratio < 1.50:
        score = -1.0
    else:
        score = -2.0
    return (
        score,
        ratio,
        {
            "forward_over_trailing_pe": ratio,
            "trailing_pe": info.trailing_pe,
            "forward_pe": info.forward_pe,
        },
    )


def _fcf_yield_score(
    info: ValuationInfo,
    ten_year_yield_pct: float | None,
) -> tuple[float, float | None, dict[str, object]]:
    """FCF yield spread vs 10y treasury yield.

    Both inputs are percents; spread is in percentage points.
    """
    if (
        info.free_cash_flow is None
        or info.market_cap is None
        or info.market_cap <= 0
        or ten_year_yield_pct is None
    ):
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "reason": "missing FCF, market_cap, or 10y yield",
                "fcf": info.free_cash_flow,
                "market_cap": info.market_cap,
                "ten_year_yield_pct": ten_year_yield_pct,
            },
        )

    fcf_yield_pct = (info.free_cash_flow / info.market_cap) * 100.0
    spread = fcf_yield_pct - ten_year_yield_pct

    if spread > 3.0:
        score = 2.0
    elif spread > 1.0:
        score = 1.0
    elif spread > -1.0:
        score = 0.0
    else:
        score = -1.0

    return (
        score,
        spread,
        {
            "fcf_yield_pct": fcf_yield_pct,
            "ten_year_yield_pct": ten_year_yield_pct,
            "spread_pp": spread,
        },
    )


def _peg_ratio_score(
    info: ValuationInfo,
) -> tuple[float, float | None, dict[str, object]]:
    """Score by PEG. None / negative PEG → score=0 + metadata."""
    peg = info.peg_ratio
    if peg is None or peg <= 0:
        return (
            0.0,
            None,
            {
                "missing_data": True,
                "reason": "peg unavailable (no growth, negative earnings, or yfinance missing)",
                "peg_ratio": peg,
            },
        )
    if peg < 1.0:
        score = 1.0
    elif peg < 2.0:
        score = 0.0
    elif peg < 3.0:
        score = -1.0
    else:
        score = -2.0
    return score, peg, {"peg_ratio": peg}


def compute_valuation(
    ticker: str,
    *,
    valuation_info: ValuationInfo,
    ten_year_yield_pct: float | None,
    as_of: datetime,
) -> PillarScore:
    """Compute the valuation `PillarScore` for one ticker (SPEC §6).

    ETFs (SPY, XLE) return score=0, weight=0 (defensive — Layer 2 is
    bypassed for ETFs upstream).
    """
    if ticker.upper() in {t.upper() for t in settings.etf_list}:
        logger.info("valuation_etf_skip", ticker=ticker.upper())
        return _etf_skip_pillar_generic("valuation", ticker, VALUATION_PILLAR_WEIGHT)

    pe_score, pe_value, pe_meta = _pe_vs_own_historical_score(valuation_info)
    fcf_score, fcf_value, fcf_meta = _fcf_yield_score(valuation_info, ten_year_yield_pct)
    peg_score, peg_value, peg_meta = _peg_ratio_score(valuation_info)

    signals = [
        _build_signal(
            name="pe_vs_own_historical",
            value=float(pe_value) if pe_value is not None else 0.0,
            score=pe_score,
            weight=VALUATION_WEIGHTS["pe_vs_own_historical"],
            source="yfinance:info",
            timestamp=as_of,
            metadata=pe_meta,
        ),
        _build_signal(
            name="fcf_yield_vs_10y",
            value=float(fcf_value) if fcf_value is not None else 0.0,
            score=fcf_score,
            weight=VALUATION_WEIGHTS["fcf_yield_vs_10y"],
            source="yfinance:cashflow+fred:DGS10",
            timestamp=as_of,
            metadata=fcf_meta,
        ),
        _build_signal(
            name="peg_ratio",
            value=float(peg_value) if peg_value is not None else 0.0,
            score=peg_score,
            weight=VALUATION_WEIGHTS["peg_ratio"],
            source="yfinance:info",
            timestamp=as_of,
            metadata=peg_meta,
        ),
    ]

    pillar_score = sum(s.score * s.weight for s in signals)
    pillar_score = max(-2.0, min(2.0, pillar_score))

    logger.info(
        "valuation_scored",
        ticker=ticker.upper(),
        pillar_score=pillar_score,
        pe_score=pe_score,
        fcf_score=fcf_score,
        peg_score=peg_score,
    )

    return PillarScore(
        pillar="valuation",
        score=pillar_score,
        weight=VALUATION_PILLAR_WEIGHT,
        signals=signals,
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


def _bypass_etf(ticker: str, as_of: datetime) -> LayerScore:
    """ETFs (SPY, XLE) have no per-name fundamentals — Layer 2 doesn't apply."""
    return LayerScore(
        layer="selection",
        score=0.0,
        weight=LAYER2_WEIGHT_IN_TOTAL,
        pillars=[],
        computed_at=as_of,
        metadata={
            "etf_bypass": True,
            "reason": ("ETF - Layer 2 bypassed, decision guided by macro + technical"),
            "ticker": ticker.upper(),
        },
    )


def _eliminated(ticker: str, reasons: list[str], as_of: datetime) -> LayerScore:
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


def _insider_net_value_30d(transactions: list[InsiderTransaction], as_of: date) -> float:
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
            _insider_net_value_30d(transactions, datetime.now(UTC).date()) if transactions else 0.0
        ),
        eps_trend=eps_trend,
        price=daily.latest_close,
        sma50_weekly=_sma_weekly(weekly, 50),
        sma200_weekly=_sma_weekly(weekly, 200),
        market_cap=market_cap,
        small_cap_opt_in=small_cap_opt_in,
    )
    return inputs, transactions, eps_trend


async def _resolve_none() -> float | None:
    """Awaitable yielding `None` — used when `fred` is not configured."""
    return None


async def _safe_fetch_trend(
    ticker: str, google_trends: GoogleTrendsSource | None
) -> TrendSeries | None:
    """Best-effort google_trends fetch. Returns None on any failure.

    pytrends is flaky; we never let it kill a scoring run. If the source
    is unconfigured (None) or the retry budget is exhausted, log warning
    and return None — the pillar treats that as `google_trends_unavailable`.
    """
    if google_trends is None:
        return None
    try:
        return await google_trends.fetch_interest_over_time(ticker)
    except SourceError as exc:
        logger.warning("google_trends_fetch_failed", ticker=ticker, error=str(exc)[:200])
        return None


async def _safe_fetch_13d_13g(
    ticker: str, sec_edgar: SecEdgarSource | None, as_of: datetime
) -> Sec13DResult | None:
    """Best-effort SEC 13D/13G fetch. Returns None (→ pending signal) on failure.

    SEC EDGAR is free but rate-limited; a transient failure must never kill a
    scoring run, so we swallow `SourceError` and degrade the signal to pending.
    """
    if sec_edgar is None:
        return None
    try:
        return await sec_edgar.fetch_recent_13d_13g(ticker, as_of=as_of)
    except SourceError as exc:
        logger.warning("sec_edgar_fetch_failed", ticker=ticker, error=str(exc)[:200])
        return None


def _apply_layer2_weight_override(
    pillars: list[PillarScore],
    override: WeightsConfig | None,
) -> list[PillarScore]:
    """Rebuild pillar scores + weights from `weights_override` (Layer 2).

    Two independent dials:
      - `layer2_signal_weights[pillar_name]` rebuilds each pillar's score by
        replacing its constituent signals' weights and re-summing.
      - `layer2_pillar_weights` overrides the per-pillar weight used in the
        layer-level weighted sum.

    Both default to the production constants when None.

    NOTE: this rebuild assumes every pillar's score is `sum(s.score * s.weight)`
    (linear aggregation). If any pillar moves to a non-linear aggregator
    (max, threshold, regime-conditional, etc.), the re-sum below silently
    diverges from the pillar's real score. Extend by delegating back to the
    pillar's own combine fn rather than re-summing here.
    """
    if override is None:
        return pillars
    sig_override = override.layer2_signal_weights or {}
    pillar_weight_override = override.layer2_pillar_weights or {}

    known_pillars = {p.pillar for p in pillars}
    for unknown_pillar in set(sig_override) - known_pillars:
        logger.warning(
            "layer2_signal_weights_override_unknown_pillar",
            unknown=unknown_pillar,
            known=sorted(known_pillars),
        )
    for unknown_pillar in set(pillar_weight_override) - known_pillars:
        logger.warning(
            "layer2_pillar_weights_override_unknown_pillar",
            unknown=unknown_pillar,
            known=sorted(known_pillars),
        )

    out: list[PillarScore] = []
    for pillar in pillars:
        new_signals = pillar.signals
        new_score = pillar.score
        if pillar.pillar in sig_override:
            new_weights = sig_override[pillar.pillar]
            known_signals = {s.name for s in pillar.signals}
            unknown_signals = set(new_weights) - known_signals
            if unknown_signals:
                logger.warning(
                    "layer2_signal_weights_override_unknown_signals",
                    pillar=pillar.pillar,
                    unknown=sorted(unknown_signals),
                    known=sorted(known_signals),
                )
            new_signals = [
                (
                    s.model_copy(update={"weight": new_weights[s.name]})
                    if s.name in new_weights and s.weight != new_weights[s.name]
                    else s
                )
                for s in pillar.signals
            ]
            recomputed = sum(s.score * s.weight for s in new_signals)
            new_score = max(-2.0, min(2.0, recomputed))

        new_weight = pillar_weight_override.get(pillar.pillar, pillar.weight)
        if (
            new_signals is pillar.signals
            and new_score == pillar.score
            and new_weight == pillar.weight
        ):
            out.append(pillar)
        else:
            out.append(
                pillar.model_copy(
                    update={
                        "signals": new_signals,
                        "score": new_score,
                        "weight": new_weight,
                    }
                )
            )
    return out


async def compute_layer2(
    ticker: str,
    *,
    yfin: YFinanceSource,
    openinsider: OpenInsiderSource,
    fred: FredSource | None = None,
    google_trends: GoogleTrendsSource | None = None,
    sec_edgar: SecEdgarSource | None = None,
    market_cap: float | None = None,
    as_of: datetime | None = None,
    weights_override: WeightsConfig | None = None,
) -> LayerScore:
    """End-to-end Layer 2: filters → 5 pillars → weighted aggregate.

    Order (strict):
      1. ETF bypass (SPY, XLE) — return immediately, no fetching.
      2. Build filter inputs and run `apply_filters`. If eliminated,
         return `score=-3.0` with `metadata.reasons` — no pillar work.
      3. Fetch earnings + sentiment + valuation inputs in parallel.
      4. Score 5 pillars: 4 from real data + 1 stub (analyst_filtered).
      5. Weighted average using SPEC §6 weights as-is (no renormalization;
         stubs mute the layer honestly).

    `fred` and `google_trends` are optional for backward compatibility
    with the existing aggregator test suite (mocks pass in only `yfin`
    + `openinsider`). When either is `None` the corresponding signal
    degrades gracefully to `missing_data` metadata.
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
    # needs it). The rest of the pillar inputs go out in parallel here.
    # We use TaskGroup-style awaits per source to keep mypy's type
    # narrowing happy — `asyncio.gather` collapses heterogenous return
    # types into a single union which the downstream pillar signatures
    # reject. Each `create_task` round-trips through the event loop the
    # same way `gather` would, so concurrency is preserved.
    earnings_history_task = asyncio.create_task(yfin.fetch_earnings_history(normalized))
    quarterly_revenue_task = asyncio.create_task(yfin.fetch_quarterly_revenue(normalized))
    short_interest_task = asyncio.create_task(yfin.fetch_short_interest(normalized))
    valuation_info_task = asyncio.create_task(yfin.fetch_valuation_info(normalized))
    put_call_ratio_task = asyncio.create_task(yfin.fetch_nearest_put_call_ratio(normalized))
    trend_task = asyncio.create_task(_safe_fetch_trend(normalized, google_trends))
    filings_13d_task = asyncio.create_task(_safe_fetch_13d_13g(normalized, sec_edgar, ts))
    ten_year_task: asyncio.Task[float | None] = asyncio.create_task(
        fred.fetch_dgs10_latest() if fred is not None else _resolve_none()
    )

    earnings_history = await earnings_history_task
    quarterly_revenue = await quarterly_revenue_task
    short_interest = await short_interest_task
    valuation_info = await valuation_info_task
    put_call_ratio = await put_call_ratio_task
    trend = await trend_task
    filings_13d_13g = await filings_13d_task
    ten_year_yield_pct = await ten_year_task

    smart_money = score_smart_money(normalized, transactions_90d, ts, filings_13d_13g)
    earnings = score_earnings_momentum(
        normalized, eps_trend, earnings_history, quarterly_revenue, ts
    )
    analyst = compute_analyst_filtered(normalized)
    sentiment = compute_sentiment_contrarian(
        normalized,
        trend=trend,
        short_interest=short_interest,
        put_call_ratio=put_call_ratio,
        insider_transactions=transactions_90d,
        as_of=ts,
    )
    valuation = compute_valuation(
        normalized,
        valuation_info=valuation_info,
        ten_year_yield_pct=ten_year_yield_pct,
        as_of=ts,
    )

    pillars = [smart_money, earnings, analyst, sentiment, valuation]
    pillars = _apply_layer2_weight_override(pillars, weights_override)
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
