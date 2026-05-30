"""Point-in-time wrappers over the production sources.

Each wrapper binds an `as_of_date` and clips any returned data to
`<= as_of_date - timedelta(days=1)`. Missing PIT data returns `None`
or an empty container; we never impute, never extrapolate.

The wrappers expose the same method shape `compute_decision` consumes,
so `compute_decision` cannot tell whether it is in backtest mode.

Each PIT wrapper additionally returns its `data_quality` slot in
`status_for(signal_name)` so `SnapshotBuilder` can populate
`BacktestSnapshot.data_quality`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Protocol

import polars as pl

from src.backtest.models import DataQualityStatus
from src.sources.google_trends import TrendSeries


@dataclass(frozen=True)
class PITHorizon:
    """Binds a backtest snapshot date. All PIT data must satisfy `<= cutoff`."""

    as_of_date: date

    @property
    def cutoff(self) -> date:
        return self.as_of_date - timedelta(days=1)


class PITSource(Protocol):
    """All PIT wrappers implement at minimum these two attributes/methods."""

    horizon: PITHorizon

    def status_for(self, signal_name: str) -> DataQualityStatus: ...


# ===== FRED ALFRED PIT =====


class FredPIT:
    """Wraps FredSource. Uses FRED ALFRED's `realtime_start` query so
    historical revisions are not silently incorporated.
    """

    # TODO(sprint7): populate with every Layer 1 macro signal as the mapping
    # in src/scoring/layer1_macro.py stabilises. Today's spec hits these two.
    SIGNAL_TO_SERIES: dict[str, str] = {
        "macro.yield_curve": "DGS10",
        "macro.dxy": "DTWEXBGS",
    }

    def __init__(self, inner: Any, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon
        self._status: dict[str, DataQualityStatus] = {}

    async def fetch_series_pit(self, series_id: str) -> list[dict[str, Any]]:
        """Returns observations with `realtime_start <= horizon.cutoff`."""
        rows = await self._inner.fetch_observations_alfred(
            series_id=series_id,
            realtime_end=self.horizon.cutoff,
        )
        filtered = [
            r
            for r in rows
            if r.get("realtime_start") and r["realtime_start"] <= self.horizon.cutoff
        ]
        for signal_name, sid in self.SIGNAL_TO_SERIES.items():
            if sid == series_id:
                self._status[signal_name] = (
                    DataQualityStatus.OK if filtered else DataQualityStatus.MISSING
                )
        return filtered

    def status_for(self, signal_name: str) -> DataQualityStatus:
        return self._status.get(signal_name, DataQualityStatus.MISSING)


# ===== yfinance OHLCV PIT =====


class YFinancePIT:
    """Wraps YFinanceSource. Daily OHLCV is immutable history, so the
    PIT contract is simple: clip any bar dated `> cutoff`.
    """

    def __init__(self, inner: Any, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_ohlcv_pit(self, ticker: str, lookback_days: int) -> pl.DataFrame:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        df: pl.DataFrame = await self._inner.fetch_ohlcv(
            ticker, start=start, end=self.horizon.cutoff
        )
        return df.filter(pl.col("date") <= self.horizon.cutoff)

    def status_for(self, signal_name: str) -> DataQualityStatus:
        # yfinance daily OHLCV has full history for our watchlist horizons.
        return DataQualityStatus.OK


# ===== SEC EDGAR PIT (Form 4 + 13D/13G) =====


class SecEdgarPIT:
    """Wraps SecEdgarSource. Filings are PIT-correct out of the box (SEC
    filing dates are immutable); we still clip by `acceptedDate` defensively.
    """

    def __init__(self, inner: Any, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_form4_pit(self, ticker: str, lookback_days: int) -> list[dict[str, Any]]:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        rows = await self._inner.fetch_form4_filings(ticker, start=start, end=self.horizon.cutoff)
        return [
            r for r in rows if r.get("acceptedDate") and r["acceptedDate"] <= self.horizon.cutoff
        ]

    async def fetch_13d_13g_pit(self, ticker: str, lookback_days: int) -> list[dict[str, Any]]:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        rows = await self._inner.fetch_13d_13g_filings(ticker, start=start, end=self.horizon.cutoff)
        return [
            r for r in rows if r.get("acceptedDate") and r["acceptedDate"] <= self.horizon.cutoff
        ]

    def status_for(self, signal_name: str) -> DataQualityStatus:
        return DataQualityStatus.OK


# ===== FMP earnings PIT =====


class FmpEarningsPIT:
    """Wraps FmpSource. Earnings calendar is PIT-correct on `reportedDate`,
    but the forward-looking pieces (eps revisions / fwd P/E) are PIT-impossible
    without analyst-id-level FMP data — those stay STUB.
    """

    def __init__(self, inner: Any, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_earnings_pit(self, ticker: str, lookback_quarters: int) -> list[dict[str, Any]]:
        # ~95 days per quarter — generous, the filter at the end is the truth.
        start = self.horizon.cutoff - timedelta(days=lookback_quarters * 95)
        rows = await self._inner.fetch_earning_calendar(
            ticker, start=start, end=self.horizon.cutoff
        )
        return [
            r for r in rows if r.get("reportedDate") and r["reportedDate"] <= self.horizon.cutoff
        ]

    def status_for(self, signal_name: str) -> DataQualityStatus:
        if signal_name in {"earnings_momentum.eps_revisions", "valuation.fwd_pe"}:
            return DataQualityStatus.STUB
        return DataQualityStatus.OK


# ===== CBOE put/call PIT =====


class CboePIT:
    """Wraps CboeSource. Daily put/call ratio CSV is immutable history."""

    def __init__(self, inner: Any, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_putcall_pit(self, lookback_days: int) -> list[dict[str, Any]]:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        rows = await self._inner.fetch_putcall_daily(start=start, end=self.horizon.cutoff)
        return [r for r in rows if r["date"] <= self.horizon.cutoff]

    def status_for(self, signal_name: str) -> DataQualityStatus:
        return DataQualityStatus.OK


# ===== Google Trends PIT =====


class GoogleTrendsPIT:
    """Wraps GoogleTrendsSource. Trends has weekly granularity; we cap the
    timeframe at `cutoff` to avoid pulling the in-progress week.
    """

    def __init__(self, inner: Any, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_interest_pit(self, keyword: str, lookback_days: int) -> TrendSeries:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        result: TrendSeries = await self._inner.fetch_interest_over_time(
            keyword=keyword, start=start, end=self.horizon.cutoff
        )
        return result

    def status_for(self, signal_name: str) -> DataQualityStatus:
        return DataQualityStatus.OK


__all__ = [
    "CboePIT",
    "FmpEarningsPIT",
    "FredPIT",
    "GoogleTrendsPIT",
    "PITHorizon",
    "PITSource",
    "SecEdgarPIT",
    "YFinancePIT",
]
