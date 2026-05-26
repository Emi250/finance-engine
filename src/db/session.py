"""Async SQLAlchemy engine + session factory.

- `engine`: shared async engine, connection-pooled, configured via settings.
- `AsyncSessionLocal`: session factory (use `async with AsyncSessionLocal() as s:`).
- `get_session`: FastAPI dependency, yields a session per request.
- `session_scope`: standalone async context manager for jobs/scripts (commits or rolls back).

For Alembic migrations the sync URL (`DATABASE_URL_SYNC`) is used — see
`src/db/migrations/env.py`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.config import settings


def _build_engine() -> AsyncEngine:
    return create_async_engine(
        settings.database_url,
        echo=(settings.app_env == "dev" and settings.log_level.upper() == "DEBUG"),
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        future=True,
    )


engine: AsyncEngine = _build_engine()

AsyncSessionLocal: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency. Yields a session and ensures it's closed."""
    async with AsyncSessionLocal() as session:
        yield session


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Context manager for jobs/scripts. Commits on success, rolls back on error."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def dispose_engine() -> None:
    """Cleanly close engine connections (call on app shutdown)."""
    await engine.dispose()
