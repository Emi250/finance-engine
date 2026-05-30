"""FastAPI dependencies — cached source singletons.

Sources own a DiskCache + rate-limiter; we want a single instance per process,
not one per request. `lru_cache` makes them lazy: nothing is constructed (and
no `FRED_API_KEY` is required) until a route that depends on the source is hit.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.config import settings
from src.db.session import AsyncSessionLocal
from src.outcomes.evaluator import OutcomeEvaluator
from src.outcomes.store import OutcomeStore
from src.sources.fred import FredSource
from src.sources.google_trends import GoogleTrendsSource
from src.sources.openinsider import OpenInsiderSource
from src.sources.sec_edgar import SecEdgarSource
from src.sources.yfinance_src import YFinanceSource


@lru_cache(maxsize=1)
def get_fred_source() -> FredSource:
    return FredSource()


@lru_cache(maxsize=1)
def get_yfinance_source() -> YFinanceSource:
    return YFinanceSource()


@lru_cache(maxsize=1)
def get_openinsider_source() -> OpenInsiderSource:
    return OpenInsiderSource()


@lru_cache(maxsize=1)
def get_google_trends_source() -> GoogleTrendsSource:
    return GoogleTrendsSource()


@lru_cache(maxsize=1)
def get_sec_edgar_source() -> SecEdgarSource:
    return SecEdgarSource()


@lru_cache(maxsize=1)
def get_outcome_store() -> OutcomeStore:
    """Process-wide JSONL store under `{cache_dir parent}/.data/outcomes/`.

    The base dir matches the rest of the file-backed state (`.data/`) so
    everything that persists on disk lives in one place.
    """
    return OutcomeStore(Path(settings.outcomes_base_dir))


@lru_cache(maxsize=1)
def get_outcome_evaluator() -> OutcomeEvaluator:
    return OutcomeEvaluator(
        outcome_store=get_outcome_store(),
        yfinance_source=get_yfinance_source(),
        session_factory=AsyncSessionLocal,
    )


__all__ = [
    "get_fred_source",
    "get_google_trends_source",
    "get_openinsider_source",
    "get_outcome_evaluator",
    "get_outcome_store",
    "get_sec_edgar_source",
    "get_yfinance_source",
]
