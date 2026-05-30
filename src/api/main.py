"""FastAPI app entrypoint.

Wires structured logging, the macro router, and a `/health` probe. Per
CLAUDE.md: all I/O is async, Pydantic models cross every boundary, structlog
only.

Run with:
    uvicorn src.api.main:app --reload
"""

from __future__ import annotations

import logging

import structlog
from fastapi import FastAPI

from src.api.routes.alerts import router as alerts_router
from src.api.routes.jobs import router as jobs_router
from src.api.routes.macro import router as macro_router
from src.api.routes.outcomes import router as outcomes_router
from src.api.routes.portfolio import router as portfolio_router
from src.api.routes.tickers import router as tickers_router
from src.config import settings


def _configure_logging() -> None:
    """Bridge stdlib logging into structlog with JSON-ish key=value output."""
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.dev.ConsoleRenderer()
            if settings.app_env == "dev"
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )


_configure_logging()

app = FastAPI(
    title="Investment Decision Engine",
    description="3-layer scoring matrix (macro / selection / timing).",
    version="0.1.0",
)


@app.get("/health", tags=["meta"])
async def health() -> dict[str, str]:
    return {"status": "ok", "env": settings.app_env}


app.include_router(macro_router)
app.include_router(tickers_router)
app.include_router(portfolio_router)
app.include_router(alerts_router)
app.include_router(jobs_router)
app.include_router(outcomes_router)
