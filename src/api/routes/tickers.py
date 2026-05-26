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

from src.api.dependencies import get_openinsider_source
from src.config import settings
from src.scoring.base import PillarScore
from src.scoring.layer2_selection import INSIDER_LOOKBACK_DAYS, score_smart_money
from src.sources.base import SourceError
from src.sources.openinsider import OpenInsiderSource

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


__all__ = ["router"]
