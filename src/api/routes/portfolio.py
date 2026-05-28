"""Portfolio REST endpoints (SPEC §11) — single-user, no auth.

CRUD over the JSON-backed portfolio store. `GET /portfolio` augments the raw
state with a valuation summary (total_value, positions_pct, sector_breakdown,
cash_pct) computed from current prices fetched in parallel via yfinance.

Failures degrade gracefully: a missing portfolio file returns the defaults
(`cash=100000`, no positions); price-fetch errors fall back to cost_basis
inside the Portfolio model.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Path, status
from pydantic import BaseModel, Field

from src.api.dependencies import get_yfinance_source
from src.models.portfolio import Portfolio, Position
from src.portfolio.store import load_portfolio, save_portfolio
from src.sources.yfinance_src import YFinanceSource

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/portfolio", tags=["portfolio"])


# ===== Wire models =====


class PortfolioValuation(BaseModel):
    """Computed view of the portfolio at current prices."""

    positions: dict[str, Position]
    cash: float
    last_updated: datetime
    total_value: float
    positions_pct: dict[str, float]
    sector_breakdown: dict[str, float]
    cash_pct: float


class PortfolioUpdateRequest(BaseModel):
    """Body for `PUT /portfolio` — replaces the whole state."""

    positions: dict[str, Position] = Field(default_factory=dict)
    cash: float = Field(ge=0)


# ===== Helpers =====


async def _fetch_prices(portfolio: Portfolio, yfin: YFinanceSource) -> dict[str, float]:
    """Fetch latest close for every held ticker in parallel. Failures are
    silently dropped — the Portfolio model falls back to cost_basis when a
    ticker is absent from the prices dict."""
    tickers = list(portfolio.positions.keys())
    if not tickers:
        return {}
    fetched = await asyncio.gather(
        *(yfin.fetch_current_price(t) for t in tickers),
        return_exceptions=True,
    )
    prices: dict[str, float] = {}
    for t, value in zip(tickers, fetched, strict=True):
        if isinstance(value, BaseException):
            logger.warning("portfolio_price_fetch_failed", ticker=t, error=str(value)[:200])
            continue
        if isinstance(value, (int, float)) and value > 0:
            prices[t] = float(value)
    return prices


def _sector_breakdown(portfolio: Portfolio, prices: dict[str, float]) -> dict[str, float]:
    """% of total portfolio value per distinct sector (positions without a sector
    are grouped under the literal key 'unknown')."""
    sectors = {pos.sector or "unknown" for pos in portfolio.positions.values()}
    return {
        sector: portfolio.sector_pct(sector, prices)
        if sector != "unknown"
        else _unknown_pct(portfolio, prices)
        for sector in sectors
    }


def _unknown_pct(portfolio: Portfolio, prices: dict[str, float]) -> float:
    total = portfolio.total_value(prices)
    if total <= 0:
        return 0.0
    unknown_value = sum(
        pos.shares * portfolio._price_for(t, prices)
        for t, pos in portfolio.positions.items()
        if pos.sector is None
    )
    return unknown_value / total * 100.0


async def _valuation(portfolio: Portfolio, yfin: YFinanceSource) -> PortfolioValuation:
    prices = await _fetch_prices(portfolio, yfin)
    return PortfolioValuation(
        positions=portfolio.positions,
        cash=portfolio.cash,
        last_updated=portfolio.last_updated,
        total_value=portfolio.total_value(prices),
        positions_pct={t: portfolio.position_pct(t, prices) for t in portfolio.positions},
        sector_breakdown=_sector_breakdown(portfolio, prices),
        cash_pct=portfolio.cash_pct(prices),
    )


# ===== Endpoints =====


@router.get("", response_model=PortfolioValuation, summary="Current portfolio state + valuation")
async def get_portfolio(
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
) -> PortfolioValuation:
    portfolio = await load_portfolio()
    return await _valuation(portfolio, yfin)


@router.put("", response_model=PortfolioValuation, summary="Replace the entire portfolio state")
async def replace_portfolio(
    body: PortfolioUpdateRequest,
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
) -> PortfolioValuation:
    portfolio = Portfolio(
        positions=body.positions,
        cash=body.cash,
        last_updated=datetime.now(UTC),
    )
    await save_portfolio(portfolio)
    return await _valuation(portfolio, yfin)


@router.post(
    "/positions",
    response_model=PortfolioValuation,
    summary="Add or update a single position",
)
async def upsert_position(
    body: Position,
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
) -> PortfolioValuation:
    portfolio = await load_portfolio()
    portfolio.positions[body.ticker.upper()] = body.model_copy(
        update={"ticker": body.ticker.upper()}
    )
    portfolio.last_updated = datetime.now(UTC)
    await save_portfolio(portfolio)
    return await _valuation(portfolio, yfin)


@router.delete(
    "/positions/{ticker}",
    response_model=PortfolioValuation,
    summary="Remove a position",
)
async def remove_position(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
) -> PortfolioValuation:
    portfolio = await load_portfolio()
    normalized = ticker.upper()
    if normalized not in portfolio.positions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"ticker {normalized!r} not in portfolio",
        )
    del portfolio.positions[normalized]
    portfolio.last_updated = datetime.now(UTC)
    await save_portfolio(portfolio)
    return await _valuation(portfolio, yfin)


__all__ = ["PortfolioValuation", "router"]
