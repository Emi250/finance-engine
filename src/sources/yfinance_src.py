"""yfinance source — async-friendly wrapper around the sync yfinance library.

yfinance is a sync scraper of Yahoo Finance (uses `requests`, not `httpx`).
We can't satisfy CLAUDE.md's "no sync HTTP in async paths" rule directly, so
every yfinance call is offloaded to a threadpool via `asyncio.to_thread`. The
event loop stays unblocked; the rest of `AbstractSource`'s runtime
(rate-limit, retry, cache, structlog) is reused as-is.

Methods:
- `fetch_history(ticker, period, interval)` → `PriceHistory`
- `fetch_option_expirations(ticker)`        → `list[date]`
- `fetch_option_chain(ticker, expiration)`  → `OptionChain`
- `fetch_earnings_dates(ticker, limit)`     → `EarningsCalendar`
- `fetch_company_info(ticker)`              → `CompanyInfo`
- `fetch_vix()` / `fetch_dxy()`             → convenience for SPEC §5 Layer 1

Yahoo rate-limits aggressively; default is 2 req/s. Intraday history TTL is
60s per SPEC §10; EOD / options / info default to 24h.
"""

from __future__ import annotations

import asyncio
import math
from datetime import date
from typing import Any

import requests
import yfinance as yf
from pydantic import BaseModel

from src.sources.base import AbstractSource, SourceConfig

# ===== Models =====


class PricePoint(BaseModel):
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int


class PriceHistory(BaseModel):
    ticker: str
    interval: str
    points: list[PricePoint]

    @property
    def latest(self) -> PricePoint | None:
        return self.points[-1] if self.points else None

    @property
    def latest_close(self) -> float | None:
        last = self.latest
        return last.close if last is not None else None


class OptionContract(BaseModel):
    contract_symbol: str
    strike: float
    last_price: float
    bid: float
    ask: float
    volume: int | None = None
    open_interest: int | None = None
    implied_volatility: float | None = None
    in_the_money: bool


class OptionChain(BaseModel):
    ticker: str
    expiration: date
    calls: list[OptionContract]
    puts: list[OptionContract]

    @property
    def put_call_volume_ratio(self) -> float | None:
        call_vol = sum(c.volume or 0 for c in self.calls)
        put_vol = sum(p.volume or 0 for p in self.puts)
        return (put_vol / call_vol) if call_vol > 0 else None


class EarningsEvent(BaseModel):
    date: date
    eps_estimate: float | None = None
    eps_actual: float | None = None
    surprise_pct: float | None = None


class EarningsCalendar(BaseModel):
    ticker: str
    events: list[EarningsEvent]

    @property
    def next_upcoming(self) -> EarningsEvent | None:
        today = date.today()
        upcoming = [e for e in self.events if e.date >= today]
        return min(upcoming, key=lambda e: e.date) if upcoming else None


class CompanyInfo(BaseModel):
    ticker: str
    long_name: str | None = None
    sector: str | None = None
    industry: str | None = None
    market_cap: int | None = None
    currency: str | None = None
    country: str | None = None


# ===== Helpers =====


def _float_or_none(v: Any) -> float | None:
    """Convert pandas NaN / None / '' into None; otherwise float()."""
    if v is None or v == "":
        return None
    try:
        result = float(v)
    except (ValueError, TypeError):
        return None
    return None if math.isnan(result) else result


def _int_or_none(v: Any) -> int | None:
    if v is None or v == "":
        return None
    try:
        if isinstance(v, float) and math.isnan(v):
            return None
        return int(v)
    except (ValueError, TypeError):
        return None


# ===== Source =====


class YFinanceSource(AbstractSource):
    """Async wrapper around yfinance. Offloads sync calls to a threadpool."""

    def __init__(self) -> None:
        config = SourceConfig(
            name="yfinance",
            default_cache_ttl_seconds=24 * 60 * 60,  # EOD: 24h per SPEC §10
            rate_limit_per_second=2.0,  # Yahoo aggressively rate-limits
            timeout_seconds=30.0,
            retry_attempts=3,
            retry_min_wait=2.0,
            retry_max_wait=10.0,
        )
        super().__init__(config)

    def _is_retryable(self, exc: BaseException) -> bool:
        """yfinance bubbles up requests.* errors — treat transient ones as retryable."""
        if super()._is_retryable(exc):
            return True
        if isinstance(exc, requests.exceptions.RequestException):
            response = getattr(exc, "response", None)
            if response is not None and 400 <= response.status_code < 500:
                return bool(response.status_code == 429)  # rate-limit → retry
            return True
        return False

    # ===== Generic offload =====

    async def _run_blocking(
        self,
        op_name: str,
        cache_key: str | None,
        cache_ttl: int | None,
        fn: Any,
        *args: Any,
    ) -> Any:
        """Rate-limit → cache-check → retry-wrapped to_thread → cache-set."""
        if cache_key is not None:
            cached = self.cache_get(cache_key)
            if cached is not None:
                self.logger.debug("source_cache_hit", op=op_name)
                return cached

        await self._limiter.acquire()

        async def _op() -> Any:
            return await asyncio.to_thread(fn, *args)

        result = await self.run_with_retry(_op, op_name=op_name)

        if cache_key is not None and result is not None:
            self.cache_set(cache_key, result, ttl=cache_ttl)
        return result

    # ===== Prices =====

    async def fetch_history(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        *,
        cache: bool = True,
        cache_ttl: int | None = None,
    ) -> PriceHistory:
        """Fetch OHLCV history.

        period: 1d / 5d / 1mo / 3mo / 6mo / 1y / 2y / 5y / 10y / ytd / max
        interval: 1m / 5m / 15m / 30m / 1h / 1d / 1wk / 1mo
        Intraday intervals default to 60s cache TTL per SPEC §10.
        """
        key = (
            self._cache_key("history", {"t": ticker, "p": period, "i": interval})
            if cache
            else None
        )
        ttl = cache_ttl
        if ttl is None and interval in ("1m", "5m", "15m", "30m", "1h"):
            ttl = 60  # SPEC §10: intraday prices 60s

        raw = await self._run_blocking(
            f"history({ticker},{period},{interval})",
            key,
            ttl,
            self._raw_history,
            ticker,
            period,
            interval,
        )
        return PriceHistory(
            ticker=ticker, interval=interval, points=[PricePoint(**r) for r in raw]
        )

    @staticmethod
    def _raw_history(ticker: str, period: str, interval: str) -> list[dict[str, Any]]:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
        if df is None or df.empty:
            return []
        df = df.reset_index()
        date_col = "Date" if "Date" in df.columns else "Datetime"
        rows: list[dict[str, Any]] = []
        for r in df.to_dict("records"):
            d = r[date_col]
            rows.append(
                {
                    "date": d.date() if hasattr(d, "date") else d,
                    "open": float(r["Open"]),
                    "high": float(r["High"]),
                    "low": float(r["Low"]),
                    "close": float(r["Close"]),
                    "volume": int(r["Volume"]) if not math.isnan(r["Volume"]) else 0,
                }
            )
        return rows

    # ===== Options =====

    async def fetch_option_expirations(
        self, ticker: str, *, cache: bool = True
    ) -> list[date]:
        key = self._cache_key("expirations", {"t": ticker}) if cache else None
        raw = await self._run_blocking(
            f"options({ticker})", key, None, self._raw_expirations, ticker
        )
        return [date.fromisoformat(d) for d in raw]

    @staticmethod
    def _raw_expirations(ticker: str) -> list[str]:
        return list(yf.Ticker(ticker).options or [])

    async def fetch_option_chain(
        self,
        ticker: str,
        expiration: date,
        *,
        cache: bool = True,
    ) -> OptionChain:
        key = (
            self._cache_key("chain", {"t": ticker, "e": expiration.isoformat()})
            if cache
            else None
        )
        raw = await self._run_blocking(
            f"chain({ticker},{expiration})",
            key,
            None,
            self._raw_chain,
            ticker,
            expiration.isoformat(),
        )
        return OptionChain(
            ticker=ticker,
            expiration=expiration,
            calls=[OptionContract(**c) for c in raw["calls"]],
            puts=[OptionContract(**c) for c in raw["puts"]],
        )

    @staticmethod
    def _raw_chain(ticker: str, expiration: str) -> dict[str, list[dict[str, Any]]]:
        chain = yf.Ticker(ticker).option_chain(expiration)
        return {
            "calls": YFinanceSource._opt_df_to_dicts(chain.calls),
            "puts": YFinanceSource._opt_df_to_dicts(chain.puts),
        }

    @staticmethod
    def _opt_df_to_dicts(df: Any) -> list[dict[str, Any]]:
        if df is None or df.empty:
            return []
        rows: list[dict[str, Any]] = []
        for r in df.to_dict("records"):
            rows.append(
                {
                    "contract_symbol": str(r.get("contractSymbol", "")),
                    "strike": float(r["strike"]),
                    "last_price": _float_or_none(r.get("lastPrice")) or 0.0,
                    "bid": _float_or_none(r.get("bid")) or 0.0,
                    "ask": _float_or_none(r.get("ask")) or 0.0,
                    "volume": _int_or_none(r.get("volume")),
                    "open_interest": _int_or_none(r.get("openInterest")),
                    "implied_volatility": _float_or_none(r.get("impliedVolatility")),
                    "in_the_money": bool(r.get("inTheMoney", False)),
                }
            )
        return rows

    # ===== Earnings =====

    async def fetch_earnings_dates(
        self,
        ticker: str,
        limit: int = 12,
        *,
        cache: bool = True,
    ) -> EarningsCalendar:
        key = self._cache_key("earnings", {"t": ticker, "n": limit}) if cache else None
        raw = await self._run_blocking(
            f"earnings({ticker})",
            key,
            6 * 60 * 60,  # SPEC §10: earnings 6h
            self._raw_earnings_dates,
            ticker,
            limit,
        )
        return EarningsCalendar(
            ticker=ticker, events=[EarningsEvent(**e) for e in raw]
        )

    @staticmethod
    def _raw_earnings_dates(ticker: str, limit: int) -> list[dict[str, Any]]:
        df = yf.Ticker(ticker).get_earnings_dates(limit=limit)
        if df is None or df.empty:
            return []
        df = df.reset_index()
        # yfinance uses "Earnings Date" as the timestamp index column post-reset
        date_col = "Earnings Date"
        rows: list[dict[str, Any]] = []
        for r in df.to_dict("records"):
            d = r[date_col]
            rows.append(
                {
                    "date": d.date() if hasattr(d, "date") else d,
                    "eps_estimate": _float_or_none(r.get("EPS Estimate")),
                    "eps_actual": _float_or_none(r.get("Reported EPS")),
                    "surprise_pct": _float_or_none(r.get("Surprise(%)")),
                }
            )
        return rows

    # ===== Company info =====

    async def fetch_company_info(self, ticker: str, *, cache: bool = True) -> CompanyInfo:
        key = self._cache_key("info", {"t": ticker}) if cache else None
        raw = await self._run_blocking(
            f"info({ticker})", key, 24 * 60 * 60, self._raw_info, ticker
        )
        return CompanyInfo(
            ticker=ticker,
            long_name=raw.get("longName"),
            sector=raw.get("sector"),
            industry=raw.get("industry"),
            market_cap=_int_or_none(raw.get("marketCap")),
            currency=raw.get("currency"),
            country=raw.get("country"),
        )

    @staticmethod
    def _raw_info(ticker: str) -> dict[str, Any]:
        info = yf.Ticker(ticker).info or {}
        # yfinance .info is huge and unstable — keep only the keys we use.
        return {
            k: info.get(k)
            for k in ("longName", "sector", "industry", "marketCap", "currency", "country")
        }

    # ===== Convenience: SPEC §5 Layer 1 signals =====

    async def fetch_vix(self, *, cache: bool = True) -> PriceHistory:
        """VIX (^VIX) — SPEC §5 Layer 1 macro signal."""
        return await self.fetch_history("^VIX", period="6mo", interval="1d", cache=cache)

    async def fetch_dxy(self, *, cache: bool = True) -> PriceHistory:
        """DXY (DX-Y.NYB) — SPEC §5 Layer 1 macro signal (for SMA200 trend calc)."""
        return await self.fetch_history(
            "DX-Y.NYB", period="1y", interval="1d", cache=cache
        )
