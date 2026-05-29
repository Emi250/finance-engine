"""Shared test fixtures."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from src.db.models import Base
from src.portfolio import store as portfolio_store


@pytest.fixture(autouse=True)
def _isolate_portfolio_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect the portfolio JSON store to a unique tmp path per test.

    Without this, any test that triggers `compute_decision` (which calls
    `load_portfolio()` via the risk overlay) would read `.data/portfolio.json`
    from the developer's machine if it happens to exist, breaking hermeticity.
    """
    monkeypatch.setattr(portfolio_store, "PORTFOLIO_PATH", tmp_path / "portfolio.json")


@pytest_asyncio.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    """Async SQLAlchemy session backed by an in-memory SQLite DB.

    The `decisions` table's JSONB columns are variant-mapped to JSON on
    SQLite (see `_JSONB` in `src/db/models.py`), so `Base.metadata.create_all`
    produces a runnable schema without needing Postgres in CI.

    Each test gets a fresh DB — no cross-test bleed.
    """
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sessionmaker = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with sessionmaker() as session:
        yield session
    await engine.dispose()
