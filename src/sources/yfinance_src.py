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
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import polars as pl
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


class EpsTrend(BaseModel):
    """Consensus EPS estimate evolution from yfinance `Ticker.eps_trend`.

    We only keep the current-quarter (0q) row of the upstream DataFrame —
    that's what the earnings_momentum pillar (SPEC §6) compares to spot
    upward / downward consensus revisions over the last 90 days.
    """

    ticker: str
    current_q_estimate: float | None = None
    current_q_estimate_90d_ago: float | None = None


class EarningsSurprise(BaseModel):
    """One reported quarter — actual vs. analyst estimate at the time."""

    quarter_date: date
    eps_actual: float | None = None
    eps_estimate: float | None = None
    surprise_pct: float | None = None


class EarningsHistory(BaseModel):
    """List of reported quarters, most recent first."""

    ticker: str
    quarters: list[EarningsSurprise]

    @property
    def latest(self) -> EarningsSurprise | None:
        return self.quarters[0] if self.quarters else None


class QuarterlyRevenue(BaseModel):
    """Quarterly total revenue from yfinance `Ticker.quarterly_financials`.

    `quarters` is `(quarter_end_date, revenue)` ordered newest first. YoY
    growth needs Q0 and Q-4 so at least 5 quarters of history; younger names
    (NU, VIST) will return `None` for `yoy_growth_pct`.
    """

    ticker: str
    quarters: list[tuple[date, float]]

    @property
    def yoy_growth_pct(self) -> float | None:
        if len(self.quarters) < 5:
            return None
        latest_rev = self.quarters[0][1]
        year_ago_rev = self.quarters[4][1]
        if year_ago_rev == 0:
            return None
        return (latest_rev - year_ago_rev) / abs(year_ago_rev) * 100


class CompanyInfo(BaseModel):
    ticker: str
    long_name: str | None = None
    sector: str | None = None
    industry: str | None = None
    market_cap: int | None = None
    currency: str | None = None
    country: str | None = None


class ShortInterest(BaseModel):
    """Short-interest snapshot from `Ticker.info` keys.

    `short_percent_of_float` is a fraction (0.12 = 12%) per yfinance's
    convention; `short_ratio` is days-to-cover. Any/all fields can be `None`
    when Yahoo's snapshot is missing — that's a normal state for thinly
    covered names and the SPEC §6 short_interest_dynamics signal degrades
    gracefully to score=0 when missing.
    """

    ticker: str
    short_percent_of_float: float | None = None
    shares_short: int | None = None
    short_ratio: float | None = None


class ValuationInfo(BaseModel):
    """Valuation snapshot from `Ticker.info` + cashflow statement.

    `free_cash_flow` is the trailing-twelve-months figure when yfinance
    exposes it directly; otherwise computed as `Operating Cash Flow -
    Capital Expenditures` from `Ticker.cashflow`. `peg_ratio` prefers
    `trailingPegRatio` (newer key) and falls back to `pegRatio`.

    All fields are `None`-tolerant — financials with negative or missing
    earnings (BRK.B, early-stage growth) won't have P/E, and the consuming
    valuation pillar degrades each signal independently.
    """

    ticker: str
    trailing_pe: float | None = None
    forward_pe: float | None = None
    peg_ratio: float | None = None
    market_cap: float | None = None
    free_cash_flow: float | None = None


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
            self._cache_key("history", {"t": ticker, "p": period, "i": interval}) if cache else None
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
        return PriceHistory(ticker=ticker, interval=interval, points=[PricePoint(**r) for r in raw])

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

    async def fetch_ohlcv(
        self,
        ticker: str,
        *,
        start: date,
        end: date,
    ) -> pl.DataFrame:
        """PIT-mode daily OHLCV fetch returning a `polars.DataFrame`.

        Production uses `fetch_history(ticker, period=...)` which returns
        a `PriceHistory` Pydantic model relative to "now". This variant
        takes an explicit `[start, end]` window (both inclusive) and
        returns a `polars.DataFrame` with columns
        `date, open, high, low, close, volume` so the backtest pipeline
        (Polars-first) consumes it without conversion.

        yfinance's `Ticker.history(start, end)` is end-exclusive, so we
        add one day before the call and then filter `date <= end` to
        present an inclusive contract upstream. The wrapper
        (`YFinancePIT`) re-clips defensively even though Yahoo shouldn't
        return future bars for a past `end`.
        """
        key = self._cache_key(
            "ohlcv_pit",
            {"t": ticker, "s": start.isoformat(), "e": end.isoformat()},
        )
        raw = await self._run_blocking(
            f"ohlcv_pit({ticker},{start},{end})",
            key,
            None,  # EOD history is immutable — no TTL needed
            self._raw_ohlcv_pit,
            ticker,
            start,
            end,
        )
        schema = {
            "date": pl.Date,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Int64,
        }
        if not raw:
            return pl.DataFrame(schema=schema)
        df = pl.DataFrame(raw, schema=schema)
        return df.filter(pl.col("date") <= end)

    @staticmethod
    def _raw_ohlcv_pit(ticker: str, start: date, end: date) -> list[dict[str, Any]]:
        # yfinance treats `end` as exclusive — add 1 day so callers' inclusive
        # `end` actually surfaces. The post-fetch filter trims back to <= end.
        df = yf.Ticker(ticker).history(
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            interval="1d",
            auto_adjust=False,
        )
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

    async def fetch_option_expirations(self, ticker: str, *, cache: bool = True) -> list[date]:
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
            self._cache_key("chain", {"t": ticker, "e": expiration.isoformat()}) if cache else None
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
        return EarningsCalendar(ticker=ticker, events=[EarningsEvent(**e) for e in raw])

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

    # ===== EPS trend (consensus revisions) =====

    async def fetch_eps_trend(self, ticker: str, *, cache: bool = True) -> EpsTrend:
        """Fetch `Ticker.eps_trend` and extract the current-quarter (0q) row.

        Yahoo's table is small (4 rows × 5 columns) so we don't bother with a
        rich Pydantic representation — only the two values the
        `eps_revisions_pct_90d` signal compares are kept.
        """
        key = self._cache_key("eps_trend", {"t": ticker}) if cache else None
        raw = await self._run_blocking(
            f"eps_trend({ticker})",
            key,
            6 * 60 * 60,  # SPEC §10: earnings-related data 6h
            self._raw_eps_trend,
            ticker,
        )
        return EpsTrend(
            ticker=ticker,
            current_q_estimate=raw.get("current_q_estimate"),
            current_q_estimate_90d_ago=raw.get("current_q_estimate_90d_ago"),
        )

    @staticmethod
    def _raw_eps_trend(ticker: str) -> dict[str, float | None]:
        df = yf.Ticker(ticker).eps_trend
        if df is None or df.empty or "0q" not in df.index:
            return {"current_q_estimate": None, "current_q_estimate_90d_ago": None}
        row = df.loc["0q"]
        return {
            "current_q_estimate": _float_or_none(row.get("current")),
            "current_q_estimate_90d_ago": _float_or_none(row.get("90daysAgo")),
        }

    # ===== Earnings history (beats / misses) =====

    async def fetch_earnings_history(self, ticker: str, *, cache: bool = True) -> EarningsHistory:
        """Fetch reported-quarter actuals vs. estimates from `earnings_history`.

        Newest quarter is first. yfinance occasionally omits the
        `surprisePercent` column — we recompute from actual/estimate when it
        is missing so the downstream scorer doesn't have to.
        """
        key = self._cache_key("earnings_history", {"t": ticker}) if cache else None
        raw = await self._run_blocking(
            f"earnings_history({ticker})",
            key,
            6 * 60 * 60,
            self._raw_earnings_history,
            ticker,
        )
        return EarningsHistory(
            ticker=ticker,
            quarters=[EarningsSurprise(**q) for q in raw],
        )

    @staticmethod
    def _raw_earnings_history(ticker: str) -> list[dict[str, Any]]:
        df = yf.Ticker(ticker).earnings_history
        if df is None or df.empty:
            return []
        # Index is the quarter timestamp; reset to a column.
        df = df.reset_index()
        # The reset_index column is whatever the original index name was —
        # commonly "quarter" or "Quarter".
        date_col = next(
            (c for c in df.columns if str(c).lower() in {"quarter", "index", "date"}),
            df.columns[0],
        )
        # Sort newest first (yfinance is usually oldest-first).
        df = df.sort_values(date_col, ascending=False)
        rows: list[dict[str, Any]] = []
        for r in df.to_dict("records"):
            d = r[date_col]
            if hasattr(d, "date"):
                qd = d.date()
            elif isinstance(d, date):
                qd = d
            else:
                continue  # skip malformed row
            actual = _float_or_none(r.get("epsActual"))
            estimate = _float_or_none(r.get("epsEstimate"))
            raw_pct = _float_or_none(r.get("surprisePercent"))
            # yfinance's `earnings_history.surprisePercent` is the decimal
            # fraction ((actual - estimate) / estimate), e.g. 0.0522 = 5.22%.
            # We standardize to percentage (5.22) here so downstream scorers
            # can use natural thresholds (>5%, etc).
            if raw_pct is not None:
                surprise_pct = raw_pct * 100.0
            elif actual is not None and estimate is not None and estimate != 0:
                surprise_pct = (actual - estimate) / abs(estimate) * 100.0
            else:
                surprise_pct = None
            rows.append(
                {
                    "quarter_date": qd,
                    "eps_actual": actual,
                    "eps_estimate": estimate,
                    "surprise_pct": surprise_pct,
                }
            )
        return rows

    # ===== Quarterly revenue (YoY) =====

    async def fetch_quarterly_revenue(self, ticker: str, *, cache: bool = True) -> QuarterlyRevenue:
        """Pull `Total Revenue` from yfinance `quarterly_financials`.

        Yahoo orders columns newest-first; we preserve that. ETFs return an
        empty DataFrame, so does any ticker whose financials Yahoo doesn't
        serve — caller gets `quarters=[]` and `yoy_growth_pct=None`.
        """
        key = self._cache_key("quarterly_revenue", {"t": ticker}) if cache else None
        raw = await self._run_blocking(
            f"quarterly_revenue({ticker})",
            key,
            6 * 60 * 60,
            self._raw_quarterly_revenue,
            ticker,
        )
        quarters: list[tuple[date, float]] = [(date.fromisoformat(d), v) for d, v in raw]
        return QuarterlyRevenue(ticker=ticker, quarters=quarters)

    @staticmethod
    def _raw_quarterly_revenue(ticker: str) -> list[tuple[str, float]]:
        df = yf.Ticker(ticker).quarterly_financials
        if df is None or df.empty or "Total Revenue" not in df.index:
            return []
        row = df.loc["Total Revenue"]
        # Columns are pd.Timestamp; sort newest first.
        items = sorted(
            row.items(),
            key=lambda kv: kv[0],
            reverse=True,
        )
        out: list[tuple[str, float]] = []
        for col, val in items:
            v = _float_or_none(val)
            if v is None:
                continue
            d = col.date() if hasattr(col, "date") else col
            out.append((d.isoformat(), v))
        return out

    # ===== Company info =====

    async def fetch_company_info(self, ticker: str, *, cache: bool = True) -> CompanyInfo:
        key = self._cache_key("info", {"t": ticker}) if cache else None
        raw = await self._run_blocking(f"info({ticker})", key, 24 * 60 * 60, self._raw_info, ticker)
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

    # ===== Spot price + sector (Risk Management overlay) =====

    async def fetch_current_price(self, ticker: str, *, cache: bool = True) -> float | None:
        """Latest available close — used by the Risk Management overlay for
        portfolio valuation. Pulls a short 5d daily window (cached 60s) and
        returns the last close. None if the ticker has no recent prints."""
        history = await self.fetch_history(
            ticker, period="5d", interval="1d", cache=cache, cache_ttl=60
        )
        return history.latest_close

    # ===== Historical close at a specific date (outcome tracking) =====

    async def fetch_price_at_date(
        self, ticker: str, target: date, *, cache: bool = True
    ) -> tuple[Decimal, date] | None:
        """Return the close on `target`, falling back to the prior trading day.

        Behavior contract (used by `OutcomeEvaluator`):
        - `target > today` → `None` (we don't predict the future).
        - If `target` is a weekend or US holiday, walk backwards until we
          find a trading day. Give up after 5 calendar days of gap —
          that's almost always a permanently delisted ticker.
        - On success returns `(Decimal close, actual_trading_date)` so the
          caller can record which day was effectively measured.

        Cached for 30 days under `price_at_date::{ticker}::{date}`. Closed
        prices are immutable, so we never want to refetch.
        """
        if target > date.today():
            return None

        key = (
            self._cache_key("price_at_date", {"t": ticker.upper(), "d": target.isoformat()})
            if cache
            else None
        )
        raw = await self._run_blocking(
            f"price_at_date({ticker},{target})",
            key,
            30 * 24 * 60 * 60,  # 30 days — closed prices are immutable
            self._raw_price_at_date,
            ticker,
            target.isoformat(),
        )
        if raw is None:
            return None
        return Decimal(str(raw["close"])), date.fromisoformat(raw["actual_date"])

    @staticmethod
    def _raw_price_at_date(ticker: str, target_iso: str) -> dict[str, Any] | None:
        target = date.fromisoformat(target_iso)
        # Pull a window that contains `target` plus a 7-day backwards cushion;
        # yfinance's `end` parameter is exclusive so we add one day.
        start = target - timedelta(days=7)
        end = target + timedelta(days=1)
        df = yf.Ticker(ticker).history(
            start=start.isoformat(),
            end=end.isoformat(),
            interval="1d",
            auto_adjust=False,
        )
        if df is None or df.empty:
            return None
        df = df.reset_index()
        date_col = "Date" if "Date" in df.columns else "Datetime"
        # Latest trading day on or before `target` within the 5-day backoff.
        cutoff = target - timedelta(days=5)
        best_date: date | None = None
        best_close: float | None = None
        for r in df.to_dict("records"):
            d = r[date_col]
            row_date = d.date() if hasattr(d, "date") else d
            if not isinstance(row_date, date):
                continue
            if row_date > target or row_date < cutoff:
                continue
            close = _float_or_none(r["Close"])
            if close is None:
                continue
            if best_date is None or row_date > best_date:
                best_date = row_date
                best_close = close
        if best_date is None or best_close is None:
            return None
        return {"actual_date": best_date.isoformat(), "close": best_close}

    async def fetch_sector(self, ticker: str, *, cache: bool = True) -> str | None:
        """Sector classification (e.g. 'Technology', 'Financials') for the
        Risk Management overlay's `max_sector_pct` rule. Wraps
        `fetch_company_info` which already caches `Ticker.info` for 24h."""
        try:
            info = await self.fetch_company_info(ticker, cache=cache)
        except Exception as exc:  # noqa: BLE001 — degrade to None so the rule can skip
            self.logger.warning(
                "sector_lookup_failed",
                ticker=ticker,
                error=str(exc)[:200],
            )
            return None
        return info.sector

    # ===== Short interest =====

    async def fetch_short_interest(self, ticker: str, *, cache: bool = True) -> ShortInterest:
        """Pull short-interest snapshot from `Ticker.info`.

        Yahoo refreshes these fields ~twice a month (in line with FINRA's
        reporting cadence); 24h cache TTL is fine.
        """
        key = self._cache_key("short_interest", {"t": ticker}) if cache else None
        raw = await self._run_blocking(
            f"short_interest({ticker})",
            key,
            24 * 60 * 60,
            self._raw_short_interest,
            ticker,
        )
        return ShortInterest(
            ticker=ticker,
            short_percent_of_float=raw.get("short_percent_of_float"),
            shares_short=raw.get("shares_short"),
            short_ratio=raw.get("short_ratio"),
        )

    @staticmethod
    def _raw_short_interest(ticker: str) -> dict[str, Any]:
        info = yf.Ticker(ticker).info or {}
        return {
            "short_percent_of_float": _float_or_none(info.get("shortPercentOfFloat")),
            "shares_short": _int_or_none(info.get("sharesShort")),
            "short_ratio": _float_or_none(info.get("shortRatio")),
        }

    # ===== Valuation =====

    async def fetch_valuation_info(self, ticker: str, *, cache: bool = True) -> ValuationInfo:
        """Pull P/E, PEG, market cap and FCF.

        Free cash flow is the TTM figure when Yahoo exposes it directly via
        `Ticker.info['freeCashflow']`; otherwise we compute it from
        `Ticker.cashflow` as `Operating Cash Flow + Capital Expenditures`
        (yfinance reports capex as a negative number, so addition is the
        correct operator).
        """
        key = self._cache_key("valuation_info", {"t": ticker}) if cache else None
        raw = await self._run_blocking(
            f"valuation_info({ticker})",
            key,
            24 * 60 * 60,
            self._raw_valuation_info,
            ticker,
        )
        return ValuationInfo(
            ticker=ticker,
            trailing_pe=raw.get("trailing_pe"),
            forward_pe=raw.get("forward_pe"),
            peg_ratio=raw.get("peg_ratio"),
            market_cap=raw.get("market_cap"),
            free_cash_flow=raw.get("free_cash_flow"),
        )

    @staticmethod
    def _raw_valuation_info(ticker: str) -> dict[str, Any]:
        t = yf.Ticker(ticker)
        info = t.info or {}

        peg = _float_or_none(info.get("trailingPegRatio"))
        if peg is None:
            peg = _float_or_none(info.get("pegRatio"))

        fcf = _float_or_none(info.get("freeCashflow"))
        if fcf is None:
            fcf = YFinanceSource._fcf_from_cashflow(t)

        return {
            "trailing_pe": _float_or_none(info.get("trailingPE")),
            "forward_pe": _float_or_none(info.get("forwardPE")),
            "peg_ratio": peg,
            "market_cap": _float_or_none(info.get("marketCap")),
            "free_cash_flow": fcf,
        }

    @staticmethod
    def _fcf_from_cashflow(t: Any) -> float | None:
        """Best-effort FCF from the latest column of `Ticker.cashflow`.

        Tries `Free Cash Flow` first; falls back to `Operating Cash Flow +
        Capital Expenditures`. Returns `None` when neither path works
        (financials with empty statements, freshly-IPO'd names without
        full filings).
        """
        try:
            df = t.cashflow
        except Exception:  # noqa: BLE001 — yfinance sometimes raises on missing data
            return None
        if df is None or df.empty:
            return None
        latest_col = df.columns[0]
        if "Free Cash Flow" in df.index:
            return _float_or_none(df.at["Free Cash Flow", latest_col])
        ocf = (
            _float_or_none(df.at["Operating Cash Flow", latest_col])
            if "Operating Cash Flow" in df.index
            else None
        )
        capex = (
            _float_or_none(df.at["Capital Expenditure", latest_col])
            if "Capital Expenditure" in df.index
            else None
        )
        if ocf is not None and capex is not None:
            # capex is negative on the cashflow statement (a use of cash),
            # so OCF + capex == OCF - |capex| == FCF.
            return ocf + capex
        return None

    # ===== Options: nearest-expiry put/call ratio =====

    async def fetch_nearest_put_call_ratio(
        self, ticker: str, *, cache: bool = True
    ) -> float | None:
        """Put/call **volume** ratio for the nearest-dated options expiry.

        Returns `None` when:
          - The ticker has no listed options (small caps, some ETFs)
          - The chain has zero call volume (avoid div-by-zero)
        Callers (sentiment_contrarian pillar) treat `None` as
        "missing data" → score=0 + metadata flag.
        """
        try:
            expirations = await self.fetch_option_expirations(ticker, cache=cache)
        except Exception as exc:  # noqa: BLE001 — degrade to None on any failure
            self.logger.warning("options_chain_unavailable", ticker=ticker, error=str(exc)[:200])
            return None
        if not expirations:
            return None
        chain = await self.fetch_option_chain(ticker, expirations[0], cache=cache)
        return chain.put_call_volume_ratio

    # ===== Convenience: SPEC §5 Layer 1 signals =====

    async def fetch_vix(self, *, cache: bool = True) -> PriceHistory:
        """VIX (^VIX) — SPEC §5 Layer 1 macro signal."""
        return await self.fetch_history("^VIX", period="6mo", interval="1d", cache=cache)

    async def fetch_dxy(self, *, cache: bool = True) -> PriceHistory:
        """DXY (DX-Y.NYB) — SPEC §5 Layer 1 macro signal (for SMA200 trend calc)."""
        return await self.fetch_history("DX-Y.NYB", period="1y", interval="1d", cache=cache)
