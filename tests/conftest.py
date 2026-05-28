"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.portfolio import store as portfolio_store


@pytest.fixture(autouse=True)
def _isolate_portfolio_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect the portfolio JSON store to a unique tmp path per test.

    Without this, any test that triggers `compute_decision` (which calls
    `load_portfolio()` via the risk overlay) would read `.data/portfolio.json`
    from the developer's machine if it happens to exist, breaking hermeticity.
    """
    monkeypatch.setattr(portfolio_store, "PORTFOLIO_PATH", tmp_path / "portfolio.json")
