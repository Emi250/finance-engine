"""PIT wrappers MUST not leak future data. Each wrapper test feeds a
mocked source with rows on both sides of as_of_date and asserts only
the past survives. This is the anti-look-ahead contract.
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import AsyncMock

import polars as pl
import pytest
from src.backtest.models import DataQualityStatus
from src.backtest.pit_sources import (
    CboePIT,
    FmpEarningsPIT,
    FredPIT,
    GoogleTrendsPIT,
    PITHorizon,
    SecEdgarPIT,
    YFinancePIT,
)
from src.sources.google_trends import TrendSeries

# ===== FRED =====


@pytest.mark.asyncio
async def test_fred_pit_clips_future_observations() -> None:
    inner = AsyncMock()
    inner.fetch_observations_alfred.return_value = [
        {"date": date(2023, 12, 1), "value": 4.1, "realtime_start": date(2023, 12, 5)},
        # future relative to as_of
        {"date": date(2024, 1, 8), "value": 4.3, "realtime_start": date(2024, 1, 12)},
    ]
    pit = FredPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    obs = await pit.fetch_series_pit("DGS10")

    assert len(obs) == 1
    assert obs[0]["date"] == date(2023, 12, 1)
    assert pit.status_for("macro.yield_curve") is DataQualityStatus.OK


@pytest.mark.asyncio
async def test_fred_pit_no_data_marks_missing() -> None:
    inner = AsyncMock()
    inner.fetch_observations_alfred.return_value = []
    pit = FredPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    obs = await pit.fetch_series_pit("DGS10")

    assert obs == []
    assert pit.status_for("macro.yield_curve") is DataQualityStatus.MISSING


# ===== yfinance =====


@pytest.mark.asyncio
async def test_yfin_pit_clips_future_bars() -> None:
    inner = AsyncMock()
    inner.fetch_ohlcv.return_value = pl.DataFrame(
        {
            # second bar is future relative to as_of=Jan 8 (cutoff=Jan 7)
            "date": [date(2023, 12, 1), date(2024, 1, 9)],
            "open": [100.0, 105.0],
            "high": [101.0, 106.0],
            "low": [99.0, 104.0],
            "close": [100.5, 105.5],
            "volume": [1_000_000, 900_000],
        }
    )
    pit = YFinancePIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    df = await pit.fetch_ohlcv_pit("MSFT", lookback_days=365)

    assert df.height == 1
    assert df["date"][0] == date(2023, 12, 1)


# ===== SEC EDGAR =====


@pytest.mark.asyncio
async def test_sec_edgar_pit_clips_form4_by_accepted_date() -> None:
    inner = AsyncMock()
    inner.fetch_form4_filings.return_value = [
        {
            "acceptedDate": date(2023, 11, 30),
            "transactionType": "P",
            "shares": 1000,
        },
        # future
        {
            "acceptedDate": date(2024, 1, 10),
            "transactionType": "P",
            "shares": 500,
        },
    ]
    pit = SecEdgarPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    filings = await pit.fetch_form4_pit("MSFT", lookback_days=90)

    assert len(filings) == 1
    assert filings[0]["acceptedDate"] == date(2023, 11, 30)


@pytest.mark.asyncio
async def test_sec_edgar_pit_clips_13d_13g_by_accepted_date() -> None:
    inner = AsyncMock()
    inner.fetch_13d_13g_filings.return_value = [
        {"acceptedDate": date(2023, 9, 15), "form": "SC 13G"},
        {"acceptedDate": date(2024, 2, 1), "form": "SC 13D"},  # future
    ]
    pit = SecEdgarPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    filings = await pit.fetch_13d_13g_pit("MSFT", lookback_days=180)

    assert len(filings) == 1
    assert filings[0]["form"] == "SC 13G"


# ===== FMP earnings =====


@pytest.mark.asyncio
async def test_fmp_earnings_pit_clips_by_reported_date() -> None:
    inner = AsyncMock()
    inner.fetch_earning_calendar.return_value = [
        {
            "reportedDate": date(2023, 10, 25),
            "epsActual": 2.99,
            "surpriseActual": 0.12,
        },
        # future
        {
            "reportedDate": date(2024, 1, 31),
            "epsActual": 3.11,
            "surpriseActual": 0.05,
        },
    ]
    pit = FmpEarningsPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    rows = await pit.fetch_earnings_pit("MSFT", lookback_quarters=4)

    assert len(rows) == 1
    assert rows[0]["reportedDate"] == date(2023, 10, 25)


def test_fmp_earnings_pit_marks_revisions_and_fwd_pe_as_stub() -> None:
    pit = FmpEarningsPIT(inner=AsyncMock(), horizon=PITHorizon(as_of_date=date(2024, 1, 8)))
    assert pit.status_for("earnings_momentum.eps_revisions") is DataQualityStatus.STUB
    assert pit.status_for("valuation.fwd_pe") is DataQualityStatus.STUB
    assert pit.status_for("earnings_momentum.surprise") is DataQualityStatus.OK


# ===== CBOE =====


@pytest.mark.asyncio
async def test_cboe_pit_clips_future_rows() -> None:
    inner = AsyncMock()
    inner.fetch_putcall_daily.return_value = [
        {"date": date(2024, 1, 5), "ratio": 0.85},
        {"date": date(2024, 1, 9), "ratio": 0.92},  # future
    ]
    pit = CboePIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    rows = await pit.fetch_putcall_pit(lookback_days=30)

    assert len(rows) == 1
    assert rows[0]["date"] == date(2024, 1, 5)


# ===== Google Trends =====


@pytest.mark.asyncio
async def test_gtrends_pit_uses_closed_timeframe() -> None:
    inner = AsyncMock()
    inner.fetch_interest_over_time.return_value = TrendSeries(
        ticker="MSFT", keyword="MSFT", weekly_values=[42.0]
    )
    horizon = PITHorizon(as_of_date=date(2024, 1, 8))
    pit = GoogleTrendsPIT(inner=inner, horizon=horizon)

    result = await pit.fetch_interest_pit(keyword="MSFT", lookback_days=90)

    # The wrapper must clamp both ends of the pytrends window — start at
    # `cutoff - lookback_days`, end at `cutoff` — so pytrends never sees the
    # in-progress week (M1).
    _args, kwargs = inner.fetch_interest_over_time.call_args
    assert kwargs["keyword"] == "MSFT"
    assert kwargs["end"] == date(2024, 1, 7)  # as_of - 1
    assert kwargs["start"] == date(2024, 1, 7) - timedelta(days=90)
    assert isinstance(result, TrendSeries)
    assert result.weekly_values == [42.0]
