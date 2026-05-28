"""FastAPI dependencies — cached source singletons.

Sources own a DiskCache + rate-limiter; we want a single instance per process,
not one per request. `lru_cache` makes them lazy: nothing is constructed (and
no `FRED_API_KEY` is required) until a route that depends on the source is hit.
"""

from __future__ import annotations

from functools import lru_cache

from src.sources.fred import FredSource
from src.sources.google_trends import GoogleTrendsSource
from src.sources.openinsider import OpenInsiderSource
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


__all__ = [
    "get_fred_source",
    "get_google_trends_source",
    "get_openinsider_source",
    "get_yfinance_source",
]
