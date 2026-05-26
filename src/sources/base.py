"""Abstract base for all external data sources.

Provides a common runtime for every source the engine talks to:

- `httpx.AsyncClient` lifecycle (`async with source.client() as client:`)
- Tenacity-based retry: 3 attempts by default, exponential backoff
  (only retries 5xx + transport/timeout errors — 4xx like 401/404 fail fast)
- DiskCache per-source namespace with configurable TTL
- Simple async rate limiter (min interval between calls)
- Structured logging via `structlog` bound to the source name

Subclasses keep their footprint minimal: instantiate a `SourceConfig`, define
typed `fetch_*` methods that delegate to `self.fetch_json(...)`, and parse the
result into Pydantic models.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from abc import ABC
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, TypeVar

import diskcache
import httpx
import structlog
from pydantic import BaseModel, Field
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.config import settings

T = TypeVar("T")

# 4xx codes that indicate a permanent client error — never retry.
NON_RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({400, 401, 403, 404, 422})


class SourceConfig(BaseModel):
    """Per-source runtime configuration."""

    name: str
    base_url: str | None = None
    default_cache_ttl_seconds: int = Field(default=3600, ge=0)
    rate_limit_per_second: float = Field(default=10.0, gt=0)
    timeout_seconds: float = Field(default=30.0, gt=0)
    retry_attempts: int = Field(default=3, ge=1)
    retry_min_wait: float = Field(default=2.0, gt=0)
    retry_max_wait: float = Field(default=10.0, gt=0)


class SourceError(Exception):
    """Wraps any source-level failure after retries are exhausted."""


class _AsyncRateLimiter:
    """Minimum-interval rate limiter — serialized across concurrent callers."""

    def __init__(self, calls_per_second: float) -> None:
        self._min_interval = 1.0 / calls_per_second
        self._last = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()


def _is_retryable_http(exc: BaseException) -> bool:
    """Default retry predicate — covers httpx 5xx + transport/timeout."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code not in NON_RETRYABLE_HTTP_STATUSES
    return isinstance(exc, httpx.TransportError | httpx.TimeoutException)


class AbstractSource(ABC):  # noqa: B024 — abstract by convention; subclasses inherit shared runtime
    """Base class for all external data sources.

    Constructor is intentionally simple — subclasses pass a fully-built
    `SourceConfig`. See `src/sources/fred.py` for the canonical example.

    Subclasses that talk to non-HTTP libraries (e.g. yfinance) override
    `_is_retryable` to add their own retryable exception types and call
    `self.run_with_retry(...)` directly instead of `fetch_json(...)`.
    """

    def __init__(self, config: SourceConfig) -> None:
        self.config = config
        self.logger = structlog.get_logger(__name__).bind(source=config.name)

        cache_root = Path(settings.cache_dir) / config.name
        cache_root.mkdir(parents=True, exist_ok=True)
        self._cache: diskcache.Cache = diskcache.Cache(str(cache_root))
        self._limiter = _AsyncRateLimiter(config.rate_limit_per_second)

    # ===== Cache helpers =====

    def _cache_key(self, endpoint: str, params: dict[str, Any] | None) -> str:
        normalized = json.dumps(params or {}, sort_keys=True, default=str)
        digest = hashlib.sha256(f"{endpoint}|{normalized}".encode()).hexdigest()[:16]
        return f"{endpoint}::{digest}"

    def cache_get(self, key: str) -> Any:
        return self._cache.get(key, default=None)

    def cache_set(self, key: str, value: Any, ttl: int | None = None) -> None:
        self._cache.set(
            key,
            value,
            expire=ttl if ttl is not None else self.config.default_cache_ttl_seconds,
        )

    def cache_clear(self) -> int:
        return int(self._cache.clear())

    def close(self) -> None:
        self._cache.close()

    # ===== HTTP client =====

    @asynccontextmanager
    async def client(self) -> AsyncIterator[httpx.AsyncClient]:
        async with httpx.AsyncClient(
            base_url=self.config.base_url or "",
            timeout=httpx.Timeout(self.config.timeout_seconds),
        ) as c:
            yield c

    # ===== Retry policy =====

    def _is_retryable(self, exc: BaseException) -> bool:
        """Override in subclasses to recognize additional retryable exceptions."""
        return _is_retryable_http(exc)

    async def run_with_retry(
        self,
        op: Callable[[], Awaitable[T]],
        *,
        op_name: str,
    ) -> T:
        """Execute an async op under this source's retry policy.

        Used by `fetch_json` (HTTP) and by sources that wrap non-HTTP libs
        via `asyncio.to_thread` (yfinance, pytrends, etc.). Any raised
        exception that survives the retry budget is wrapped in `SourceError`.
        """
        log = self.logger.bind(op=op_name)

        def _log_before_sleep(state: RetryCallState) -> None:
            exc = state.outcome.exception() if state.outcome else None
            log.warning(
                "source_op_retry",
                attempt=state.attempt_number,
                error_type=type(exc).__name__ if exc else None,
                error_msg=(str(exc)[:200] if exc else None),
            )

        @retry(
            stop=stop_after_attempt(self.config.retry_attempts),
            wait=wait_exponential(
                multiplier=1,
                min=self.config.retry_min_wait,
                max=self.config.retry_max_wait,
            ),
            retry=retry_if_exception(self._is_retryable),
            before_sleep=_log_before_sleep,
            reraise=True,
        )
        async def _attempt() -> T:
            return await op()

        try:
            return await _attempt()
        except Exception as exc:
            log.error("source_op_failed", error=str(exc)[:200])
            raise SourceError(f"{self.config.name} {op_name} failed: {exc}") from exc

    # ===== HTTP fetch =====

    async def fetch_json(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        params: dict[str, Any] | None = None,
        *,
        cache: bool = True,
        cache_ttl: int | None = None,
    ) -> Any:
        """GET an endpoint, returning parsed JSON.

        - Cache hit short-circuits and returns immediately.
        - Otherwise: rate-limit → retry on 5xx/transport/timeout → cache → return.
        - 4xx errors (except 429) propagate as `SourceError` without retry.
        """
        key = self._cache_key(endpoint, params)

        if cache:
            cached = self.cache_get(key)
            if cached is not None:
                self.logger.debug("source_cache_hit", endpoint=endpoint)
                return cached

        await self._limiter.acquire()

        async def _op() -> Any:
            self.logger.info("source_fetch_start", endpoint=endpoint)
            response = await client.get(endpoint, params=params)
            response.raise_for_status()
            self.logger.info(
                "source_fetch_ok", endpoint=endpoint, status=response.status_code
            )
            return response.json()

        data = await self.run_with_retry(_op, op_name=f"GET {endpoint}")

        if cache:
            self.cache_set(key, data, ttl=cache_ttl)
        return data
