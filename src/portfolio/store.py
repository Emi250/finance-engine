"""JSON-backed portfolio persistence — single-user MVP (SPEC §11).

Backing file: `.data/portfolio.json`. Writes are atomic-ish (whole-file
rewrites via `Path.write_text`). Sync I/O is wrapped in `asyncio.to_thread`
so the event loop stays unblocked even though the underlying file ops are
synchronous.

Default portfolio (when the file doesn't exist): `cash=100_000`,
`positions={}`. The default `last_updated` is set to "now" at first load so
the file always carries a real timestamp once persisted.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import structlog

from src.models.portfolio import Portfolio

logger = structlog.get_logger(__name__)

PORTFOLIO_PATH = Path(".data") / "portfolio.json"
DEFAULT_CASH: float = 100_000.0


def _default_portfolio() -> Portfolio:
    return Portfolio(positions={}, cash=DEFAULT_CASH, last_updated=datetime.now(UTC))


def _read_sync(path: Path) -> Portfolio:
    if not path.exists():
        return _default_portfolio()
    raw = path.read_text(encoding="utf-8")
    return Portfolio.model_validate_json(raw)


def _write_sync(path: Path, portfolio: Portfolio) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(portfolio.model_dump_json(indent=2), encoding="utf-8")


async def load_portfolio(path: Path | None = None) -> Portfolio:
    """Load the persisted portfolio, returning a default empty one if missing.

    `path=None` resolves to the module-level `PORTFOLIO_PATH` at call time —
    do NOT use `path=PORTFOLIO_PATH` as a default, because Python evaluates
    default args once at def time and tests that monkey-patch the module
    attribute would not be honored."""
    target = path if path is not None else PORTFOLIO_PATH
    portfolio = await asyncio.to_thread(_read_sync, target)
    logger.debug(
        "portfolio_loaded",
        positions=len(portfolio.positions),
        cash=portfolio.cash,
        exists=target.exists(),
    )
    return portfolio


async def save_portfolio(portfolio: Portfolio, path: Path | None = None) -> None:
    """Persist the portfolio to disk. See `load_portfolio` re: path resolution."""
    target = path if path is not None else PORTFOLIO_PATH
    await asyncio.to_thread(_write_sync, target, portfolio)
    logger.info(
        "portfolio_saved",
        positions=len(portfolio.positions),
        cash=portfolio.cash,
        path=str(target),
    )


__all__ = ["DEFAULT_CASH", "PORTFOLIO_PATH", "load_portfolio", "save_portfolio"]
