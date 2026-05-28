"""Unit tests for `src.models.portfolio` (Portfolio + Position) and the JSON store."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from src.models.portfolio import Portfolio, Position
from src.portfolio.store import load_portfolio, save_portfolio


def _make_portfolio() -> Portfolio:
    return Portfolio(
        positions={
            "MSFT": Position(
                ticker="MSFT",
                shares=100,
                cost_basis=300.0,
                entry_date=date(2026, 1, 15),
                sector="Technology",
            ),
            "NVDA": Position(
                ticker="NVDA",
                shares=50,
                cost_basis=600.0,
                entry_date=date(2026, 2, 1),
                sector="Technology",
            ),
            "JPM": Position(
                ticker="JPM",
                shares=200,
                cost_basis=180.0,
                entry_date=date(2026, 1, 20),
                sector="Financials",
            ),
        },
        cash=20_000.0,
        last_updated=datetime(2026, 5, 25, tzinfo=UTC),
    )


def test_position_pct_with_prices() -> None:
    p = _make_portfolio()
    prices = {"MSFT": 400.0, "NVDA": 800.0, "JPM": 200.0}
    # MSFT value 40k / (40k + 40k + 40k + 20k cash) = 40/140 = 28.57%
    msft_pct = p.position_pct("MSFT", prices)
    assert msft_pct == pytest.approx(28.5714, rel=1e-3)


def test_sector_pct_aggregates_same_sector() -> None:
    p = _make_portfolio()
    prices = {"MSFT": 400.0, "NVDA": 800.0, "JPM": 200.0}
    # Tech = MSFT (40k) + NVDA (40k) = 80k of 140k total = 57.14%
    tech_pct = p.sector_pct("Technology", prices)
    assert tech_pct == pytest.approx(57.1429, rel=1e-3)


def test_cash_pct() -> None:
    p = _make_portfolio()
    prices = {"MSFT": 400.0, "NVDA": 800.0, "JPM": 200.0}
    # Cash 20k / total 140k = 14.29%
    assert p.cash_pct(prices) == pytest.approx(14.2857, rel=1e-3)


def test_total_value_with_incomplete_prices_falls_back_to_cost_basis(caplog) -> None:
    """When prices dict is missing a ticker we hold, fall back to cost_basis."""
    p = _make_portfolio()
    # Missing NVDA → uses 600 * 50 = 30k for NVDA instead of current price.
    prices = {"MSFT": 400.0, "JPM": 200.0}
    total = p.total_value(prices)
    # MSFT 40k + NVDA 30k (cost) + JPM 40k + 20k cash = 130k
    assert total == pytest.approx(130_000.0, rel=1e-6)


def test_empty_portfolio_total_value_is_cash_only() -> None:
    p = Portfolio(positions={}, cash=50_000.0, last_updated=datetime(2026, 1, 1, tzinfo=UTC))
    assert p.total_value({}) == 50_000.0
    assert p.cash_pct({}) == 100.0
    assert p.position_pct("MSFT", {}) == 0.0


@pytest.mark.asyncio
async def test_save_load_roundtrip_json(tmp_path: Path) -> None:
    """Portfolio survives a save→load cycle through the JSON store."""
    path = tmp_path / "portfolio.json"
    original = _make_portfolio()
    await save_portfolio(original, path)
    loaded = await load_portfolio(path)
    assert loaded.cash == original.cash
    assert set(loaded.positions.keys()) == set(original.positions.keys())
    assert loaded.positions["MSFT"].shares == 100
    assert loaded.positions["MSFT"].cost_basis == 300.0
    assert loaded.positions["MSFT"].sector == "Technology"


@pytest.mark.asyncio
async def test_load_portfolio_returns_defaults_when_missing(tmp_path: Path) -> None:
    path = tmp_path / "does_not_exist.json"
    p = await load_portfolio(path)
    assert p.cash == 100_000.0
    assert p.positions == {}


def test_position_pct_zero_when_ticker_absent() -> None:
    p = _make_portfolio()
    assert p.position_pct("AAPL", {"AAPL": 200.0}) == 0.0


def test_cost_basis_total_property() -> None:
    pos = Position(ticker="MSFT", shares=100, cost_basis=300.0, entry_date=date(2026, 1, 15))
    assert pos.cost_basis_total == 30_000.0
