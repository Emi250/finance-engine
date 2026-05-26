"""Ticker-level routes — Layer 2 pillar drill-downs.

This is where the watchlist surfaces per-ticker scoring. First endpoint:
`GET /tickers/{ticker}/smart_money` returns the smart_money `PillarScore`
(SPEC §6) for any ticker on the active watchlist.

The pillar is computed on demand from the (currently stubbed) OpenInsider
source. Once SPEC §15 sprint 3 lands real Form 4 scraping, this route picks
up real scores automatically — no signature changes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Path, status

from src.api.dependencies import get_openinsider_source, get_yfinance_source
from src.config import settings
from src.scoring.base import LayerScore, PillarScore
from src.scoring.layer2_selection import (
    INSIDER_LOOKBACK_DAYS,
    compute_layer2,
    score_earnings_momentum,
    score_smart_money,
)
from src.scoring.layer3_timing import compute_layer3
from src.sources.base import SourceError
from src.sources.openinsider import OpenInsiderSource
from src.sources.yfinance_src import (
    EarningsHistory,
    EpsTrend,
    QuarterlyRevenue,
    YFinanceSource,
)

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/tickers", tags=["tickers"])


def _validate_ticker(ticker: str) -> str:
    """Normalize + check membership in the active watchlist (SPEC §6 universe gate)."""
    normalized = ticker.upper()
    if normalized not in {t.upper() for t in settings.watchlist}:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"ticker {normalized!r} not in active watchlist; "
                f"valid: {sorted(settings.watchlist)}"
            ),
        )
    return normalized


@router.get(
    "/{ticker}/smart_money",
    response_model=PillarScore,
    summary="Layer 2 smart_money pillar for a single ticker",
)
async def get_ticker_smart_money(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    openinsider: Annotated[OpenInsiderSource, Depends(get_openinsider_source)],
) -> PillarScore:
    """Compute the smart_money pillar (weight 0.30 in Layer 2) for `ticker`.

    Pulls insider transactions from OpenInsider (currently stubbed → empty list,
    score=0) and scores the 4 SPEC §6 signals. Only `insider_cluster_buying`
    runs against real data right now; the other three signals (13F deltas,
    13D/13G filings, congressional buys) are scored as neutral placeholders
    until their respective sources land.
    """
    normalized = _validate_ticker(ticker)

    try:
        transactions = await openinsider.fetch_recent_transactions(
            normalized, lookback_days=INSIDER_LOOKBACK_DAYS
        )
    except SourceError as exc:
        logger.error("smart_money_source_error", ticker=normalized, error=str(exc)[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream insider source failed: {exc}",
        ) from exc

    pillar = score_smart_money(normalized, transactions, datetime.now(UTC))
    return pillar


@router.get(
    "/{ticker}/earnings_momentum",
    response_model=PillarScore,
    summary="Layer 2 earnings_momentum pillar for a single ticker",
)
async def get_ticker_earnings_momentum(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
) -> PillarScore:
    """Compute the earnings_momentum pillar (weight 0.30 in Layer 2).

    Pulls three pieces of data from yfinance:
    - `Ticker.eps_trend` → consensus-revision momentum (90d)
    - `Ticker.earnings_history` → last-quarter beat/miss magnitude
    - `Ticker.quarterly_financials` → YoY revenue growth

    ETFs (SPY, XLE) short-circuit inside `score_earnings_momentum` with
    `score=0, weight=0, metadata={"skipped": True, ...}` — no yfinance calls
    are saved for them, but the data we fetch is harmless on ETFs (empty
    DataFrames). The route still issues the requests for simplicity; the
    aggregator decides what to do with the zero-weighted pillar.
    """
    normalized = _validate_ticker(ticker)

    try:
        eps_trend: EpsTrend = await yfin.fetch_eps_trend(normalized)
        earnings_history: EarningsHistory = await yfin.fetch_earnings_history(normalized)
        quarterly_revenue: QuarterlyRevenue = await yfin.fetch_quarterly_revenue(
            normalized
        )
    except SourceError as exc:
        logger.error(
            "earnings_momentum_source_error",
            ticker=normalized,
            error=str(exc)[:200],
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream yfinance source failed: {exc}",
        ) from exc

    pillar = score_earnings_momentum(
        normalized,
        eps_trend,
        earnings_history,
        quarterly_revenue,
        datetime.now(UTC),
    )
    return pillar


@router.get(
    "/{ticker}/layer2",
    response_model=LayerScore,
    summary="Full Layer 2 (selection) score with all 5 pillars",
)
async def get_ticker_layer2(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
    openinsider: Annotated[OpenInsiderSource, Depends(get_openinsider_source)],
) -> LayerScore:
    """Compute the full Layer 2 `LayerScore` for `ticker`.

    Flow (SPEC §6):
      1. ETF bypass: SPY / XLE return `score=0, weight=0.50` + `etf_bypass`
         metadata. No fetching.
      2. Filters: any failed eliminating filter returns `score=-3.0` (the
         elimination sentinel) plus the list of reasons. No pillar work.
      3. Five pillars in parallel: smart_money + earnings_momentum (real),
         plus analyst_filtered + sentiment_contrarian + valuation (stubs).
      4. Weighted aggregate WITHOUT renormalization — stubs honestly mute
         the layer score.
    """
    normalized = _validate_ticker(ticker)
    try:
        return await compute_layer2(
            normalized, yfin=yfin, openinsider=openinsider
        )
    except SourceError as exc:
        logger.error("layer2_source_error", ticker=normalized, error=str(exc)[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream source failed: {exc}",
        ) from exc


@router.get(
    "/{ticker}/layer3",
    response_model=LayerScore,
    summary="Full Layer 3 (timing) score with all 5 signals",
)
async def get_ticker_layer3(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
) -> LayerScore:
    """Compute the full Layer 3 `LayerScore` (SPEC §7).

    All 5 timing signals are surfaced in the `timing` pillar:
    `support_resistance_distance`, `rsi_weekly`, `realized_vol_regime`
    (real) plus `volume_profile`, `options_skew` (stubs). Unlike Layer 2,
    ETFs go through the same scoring path — pure technical signals apply.
    """
    normalized = _validate_ticker(ticker)
    try:
        return await compute_layer3(normalized, yfin=yfin)
    except SourceError as exc:
        logger.error("layer3_source_error", ticker=normalized, error=str(exc)[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream yfinance source failed: {exc}",
        ) from exc


__all__ = ["router"]
