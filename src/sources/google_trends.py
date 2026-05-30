"""Google Trends source — search-interest data via the unofficial pytrends library.

Per SPEC §6 this feeds the Layer 2 `sentiment_contrarian` pillar, specifically the
`google_trends_extreme` signal. The idea: extreme retail attention (very high
search interest) is contrarian-bearish (FOMO peaks tend to precede pullbacks),
while abnormally low attention can be contrarian-bullish (under-the-radar names).

Method:
- `fetch_interest_over_time(ticker, window="today 12-m")` → `TrendSeries`

Design notes:
- pytrends is sync (uses `requests`), so every call is offloaded via
  `asyncio.to_thread` to keep the event loop free.
- Google rate-limits aggressively — 429 errors are common. We override
  `_is_retryable` to recognize `pytrends.exceptions.ResponseError` and any
  `requests` exception, and configure the retry budget to back off
  ~5s → 15s → 30s (the spec's request).
- After 3 exhausted retries, the caller gets `SourceError`. The
  `sentiment_contrarian` pillar catches that and degrades to score=0 with
  `metadata.google_trends_unavailable=True` — we never let a flaky free
  scraper kill an entire scoring run.
- Cache TTL: 6h. Google Trends is weekly-granularity and updates slowly;
  there's no value in hammering it intraday.
"""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

import requests
from pydantic import BaseModel

from src.sources.base import AbstractSource, SourceConfig


class TrendSeries(BaseModel):
    """Weekly Google Trends interest-over-time series for one keyword.

    `weekly_values` is ordered oldest-first. Values are integers in [0, 100]
    where 100 is the peak in the window. We coerce to `float` so percentile
    math doesn't have to think about integer division.
    """

    ticker: str
    keyword: str
    weekly_values: list[float]

    @property
    def latest(self) -> float | None:
        return self.weekly_values[-1] if self.weekly_values else None

    @property
    def latest_percentile(self) -> float | None:
        """Percentile rank (0-100) of the most recent value vs the rest of the window.

        Returns `None` if the series is empty or has only one point. Uses
        the "strict less-than" definition: `(# values strictly below latest) /
        (n - 1) * 100`. Ties don't inflate the percentile — saturation
        (many recent peaks at 100) shows up as a value near 100 only if the
        rest of the window was lower.
        """
        if len(self.weekly_values) < 2:
            return None
        latest = self.weekly_values[-1]
        rest = self.weekly_values[:-1]
        below = sum(1 for v in rest if v < latest)
        return (below / len(rest)) * 100.0


class GoogleTrendsSource(AbstractSource):
    """Async wrapper around pytrends. Offloads sync calls to a threadpool."""

    def __init__(self) -> None:
        config = SourceConfig(
            name="google_trends",
            default_cache_ttl_seconds=6 * 60 * 60,  # 6h — weekly granularity
            rate_limit_per_second=0.5,  # be very gentle, Google bites back
            timeout_seconds=30.0,
            retry_attempts=3,
            retry_min_wait=5.0,  # spec: 5s, 15s, 30s
            retry_max_wait=30.0,
        )
        super().__init__(config)

    def _is_retryable(self, exc: BaseException) -> bool:
        """pytrends raises its own ResponseError plus requests.* — retry both.

        We treat *any* requests-side error as retryable here (rather than
        excluding 4xx like the default policy does) because pytrends
        wraps Google's responses uniformly — a 4xx from Google often
        means "I'm rate-limiting you", not "you sent a bad request".
        """
        if super()._is_retryable(exc):
            return True
        # pytrends.exceptions.ResponseError subclasses Exception, no httpx link.
        cls_name = type(exc).__name__
        if cls_name in {"ResponseError", "TooManyRequestsError"}:
            return True
        return isinstance(exc, requests.exceptions.RequestException)

    async def fetch_interest_over_time(
        self,
        ticker: str | None = None,
        *,
        keyword: str | None = None,
        keyword_suffix: str = "stock",
        window: str = "today 12-m",
        start: date | None = None,
        end: date | None = None,
        cache: bool = True,
    ) -> TrendSeries:
        """Fetch weekly search interest.

        Two calling conventions:

        - **Live** (`ticker="MSFT"`): builds keyword as `"<TICKER> stock"`
          and uses `window` (default `today 12-m`).
        - **PIT** (`keyword="MSFT", start=..., end=...`): uses `keyword`
          verbatim and builds the pytrends `timeframe` from
          `f"{start.isoformat()} {end.isoformat()}"`. Used by the backtest
          PIT wrapper to query Trends as of a historical date without
          pulling the in-progress week.

        Returns a `TrendSeries` (ordered oldest → newest). Empty series is
        a valid outcome — Google sometimes returns no data for niche
        tickers. Network / parsing failures propagate as `SourceError`
        after the retry budget is exhausted; callers catch it.
        """
        if ticker is None and keyword is None:
            raise TypeError("fetch_interest_over_time requires either `ticker` or `keyword`")

        if keyword is not None:
            kw = keyword
            normalized = (ticker or keyword).upper()
        else:
            assert ticker is not None  # narrowed by guard above
            normalized = ticker.upper()
            kw = f"{normalized} {keyword_suffix}".strip()

        timeframe = (
            f"{start.isoformat()} {end.isoformat()}"
            if start is not None and end is not None
            else window
        )

        cache_key = (
            self._cache_key("interest_over_time", {"k": kw, "w": timeframe}) if cache else None
        )
        if cache_key is not None:
            cached = self.cache_get(cache_key)
            if cached is not None:
                self.logger.debug("source_cache_hit", op="interest_over_time", ticker=normalized)
                return TrendSeries(
                    ticker=normalized,
                    keyword=kw,
                    weekly_values=[float(v) for v in cached],
                )

        await self._limiter.acquire()

        async def _op() -> list[float]:
            return await asyncio.to_thread(self._raw_interest_over_time, kw, timeframe)

        values = await self.run_with_retry(_op, op_name=f"google_trends({kw})")

        if cache_key is not None:
            self.cache_set(cache_key, values)
        return TrendSeries(ticker=normalized, keyword=kw, weekly_values=values)

    @staticmethod
    def _raw_interest_over_time(keyword: str, window: str) -> list[float]:
        """Sync pytrends call. Imported lazily so the module loads without pytrends installed.

        Returns weekly interest values (0–100) ordered oldest-first. Drops
        the `isPartial` rows that pytrends appends for the current
        incomplete week — they distort percentile math.
        """
        from pytrends.request import TrendReq

        pytrends = TrendReq(hl="en-US", tz=360)
        pytrends.build_payload(kw_list=[keyword], cat=0, timeframe=window, geo="", gprop="")
        df = pytrends.interest_over_time()
        if df is None or df.empty or keyword not in df.columns:
            return []

        # Drop partial / in-progress weeks so the latest value reflects a
        # complete week of search activity.
        if "isPartial" in df.columns:
            df = df[df["isPartial"].astype(bool) == False]  # noqa: E712

        values: list[float] = []
        for v in df[keyword].tolist():
            try:
                values.append(float(v))
            except (TypeError, ValueError):
                continue
        return values

    @staticmethod
    def _close_pytrends_session(_obj: Any) -> None:  # pragma: no cover
        """No-op placeholder; pytrends 4.x has no public close() method."""
        return None


__all__ = ["GoogleTrendsSource", "TrendSeries"]
