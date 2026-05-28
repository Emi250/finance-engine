"""Portfolio + Position Pydantic models (SPEC §11).

Used by the Risk Management overlay to evaluate per-decision constraints
against the current holdings (max position pct, max sector pct, min cash
floor, stop-loss). Pure data — persistence lives in `src/portfolio/store.py`.

Prices passed to the helpers are USD per share. When a position's price is
absent from the `prices` dict (network failure, ticker delisted, etc.) we
fall back to the position's `cost_basis` and emit a structlog warning so
the audit chain captures the imprecision.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


class Position(BaseModel):
    """One open position in the portfolio."""

    ticker: str
    shares: float = Field(gt=0)
    cost_basis: float = Field(gt=0)  # USD per share at entry
    entry_date: date
    sector: str | None = None  # None if yfinance couldn't resolve

    @property
    def cost_basis_total(self) -> float:
        return self.shares * self.cost_basis


class Portfolio(BaseModel):
    """All open positions + idle cash. Single-user MVP — no multi-account."""

    positions: dict[str, Position] = Field(default_factory=dict)
    cash: float = Field(ge=0)
    last_updated: datetime

    def _price_for(self, ticker: str, prices: dict[str, float]) -> float:
        """Return current price for `ticker`, falling back to cost_basis with a warning."""
        if ticker in prices:
            return prices[ticker]
        pos = self.positions.get(ticker)
        if pos is None:
            return 0.0
        logger.warning("price_fallback_to_cost_basis", ticker=ticker)
        return pos.cost_basis

    def position_value(self, ticker: str, prices: dict[str, float]) -> float:
        pos = self.positions.get(ticker)
        if pos is None:
            return 0.0
        return pos.shares * self._price_for(ticker, prices)

    def total_value(self, prices: dict[str, float]) -> float:
        """Cash + sum of all position values (price * shares, with cost-basis fallback)."""
        equity = sum(pos.shares * self._price_for(t, prices) for t, pos in self.positions.items())
        return self.cash + equity

    def position_pct(self, ticker: str, prices: dict[str, float]) -> float:
        """% of total portfolio value held in `ticker`. 0 if no position or no value."""
        if ticker not in self.positions:
            return 0.0
        total = self.total_value(prices)
        if total <= 0:
            return 0.0
        return self.position_value(ticker, prices) / total * 100.0

    def sector_pct(self, sector: str, prices: dict[str, float]) -> float:
        """% of total portfolio value invested in `sector`. Matches positions
        whose `sector` field equals the argument exactly (case-sensitive — the
        yfinance values like 'Technology', 'Financials' are canonical)."""
        total = self.total_value(prices)
        if total <= 0:
            return 0.0
        sector_value = sum(
            pos.shares * self._price_for(t, prices)
            for t, pos in self.positions.items()
            if pos.sector == sector
        )
        return sector_value / total * 100.0

    def cash_pct(self, prices: dict[str, float]) -> float:
        total = self.total_value(prices)
        if total <= 0:
            return 100.0  # all-cash portfolio with zero positions
        return self.cash / total * 100.0

    def model_dump_for_storage(self) -> dict[str, Any]:
        """Pass-through serialization. Kept here for symmetry with `store.py`."""
        return self.model_dump(mode="json")


__all__ = ["Portfolio", "Position"]
