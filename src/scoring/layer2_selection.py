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

from datetime import date, datetime, timedelta
from typing import Literal

import structlog
from pydantic import BaseModel, Field

from src.scoring.base import PillarScore, Signal

logger = structlog.get_logger(__name__)


# ===== Inputs =====


class InsiderTransaction(BaseModel):
    """One insider transaction, normalized from OpenInsider / Form 4 scraping."""

    insider_name: str
    role: str  # CEO, CFO, Director, 10% Owner, ...
    transaction_type: Literal["buy", "sell"]
    transaction_date: date
    shares: int = Field(ge=0)
    price: float = Field(ge=0)
    value: float = Field(ge=0)  # shares * price, magnitude only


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
    in_window = [t for t in transactions if window_start <= t.transaction_date <= as_of]

    distinct_buyers = {t.insider_name for t in in_window if t.transaction_type == "buy"}
    distinct_sellers = {t.insider_name for t in in_window if t.transaction_type == "sell"}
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


__all__ = [
    "INSIDER_LOOKBACK_DAYS",
    "InsiderTransaction",
    "SMART_MONEY_PILLAR_WEIGHT",
    "SMART_MONEY_WEIGHTS",
    "score_smart_money",
]
