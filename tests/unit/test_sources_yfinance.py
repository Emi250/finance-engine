"""Unit tests for YFinanceSource. Mocks `yf.Ticker` entirely — no network."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests
from src.config import settings
from src.sources.base import SourceError
from src.sources.yfinance_src import (
    CompanyInfo,
    EarningsCalendar,
    EarningsHistory,
    EpsTrend,
    OptionChain,
    OptionContract,
    PriceHistory,
    PricePoint,
    QuarterlyRevenue,
    YFinanceSource,
)


@pytest.fixture
def cache_dir(tmp_path, monkeypatch) -> Iterator[str]:
    monkeypatch.setattr(settings, "cache_dir", str(tmp_path))
    yield str(tmp_path)


@pytest.fixture
def yfin(cache_dir) -> Iterator[YFinanceSource]:
    src = YFinanceSource()
    src.config.retry_min_wait = 0.01
    src.config.retry_max_wait = 0.05
    yield src
    src.close()


# ===== History =====


def _ohlcv_df(dates: list[str], closes: list[float]) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame(
        {
            "Open": [c - 1 for c in closes],
            "High": [c + 1 for c in closes],
            "Low": [c - 2 for c in closes],
            "Close": closes,
            "Volume": [1_000_000] * n,
            "Dividends": [0.0] * n,
            "Stock Splits": [0.0] * n,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


async def test_fetch_history_parses_ohlcv(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.history.return_value = _ohlcv_df(["2026-01-02", "2026-01-03"], [101.0, 102.5])
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        hist = await yfin.fetch_history("AAPL", period="5d", cache=False)

    assert isinstance(hist, PriceHistory)
    assert hist.ticker == "AAPL"
    assert hist.interval == "1d"
    assert len(hist.points) == 2
    assert hist.points[0] == PricePoint(
        date=date(2026, 1, 2), open=100.0, high=102.0, low=99.0, close=101.0, volume=1_000_000
    )
    assert hist.latest_close == 102.5


async def test_fetch_history_empty_df_returns_empty(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.history.return_value = pd.DataFrame()
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        hist = await yfin.fetch_history("BOGUS", cache=False)
    assert hist.points == []
    assert hist.latest_close is None


async def test_fetch_history_uses_cache_on_second_call(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.history.return_value = _ohlcv_df(["2026-01-02"], [101.0])
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t) as factory:
        await yfin.fetch_history("AAPL", period="5d")
        await yfin.fetch_history("AAPL", period="5d")
    assert factory.call_count == 1  # 2nd call short-circuited by cache


# ===== OHLCV PIT (Polars / [start, end]) =====


async def test_fetch_ohlcv_pit_returns_polars_df(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.history.return_value = _ohlcv_df(
        ["2024-01-02", "2024-01-03", "2024-01-04"], [100.0, 101.0, 102.0]
    )
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        df = await yfin.fetch_ohlcv("MSFT", start=date(2024, 1, 1), end=date(2024, 1, 4))

    # Polars contract: 6 columns, ordered, typed.
    assert df.columns == ["date", "open", "high", "low", "close", "volume"]
    assert df.height == 3
    assert df["close"].to_list() == [100.0, 101.0, 102.0]
    assert df["date"][0] == date(2024, 1, 2)


async def test_fetch_ohlcv_pit_end_is_inclusive(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.history.return_value = _ohlcv_df(["2024-01-04", "2024-01-05"], [100.0, 101.0])
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        df = await yfin.fetch_ohlcv("MSFT", start=date(2024, 1, 1), end=date(2024, 1, 4))

    # `end` is inclusive — row dated `end` survives.
    assert df["date"].to_list() == [date(2024, 1, 4)]
    # And we ask yfinance for end+1 (since their API is end-exclusive).
    call_kwargs = mock_t.history.call_args.kwargs
    assert call_kwargs["start"] == "2024-01-01"
    assert call_kwargs["end"] == "2024-01-05"


async def test_fetch_ohlcv_pit_clips_future_bars(yfin: YFinanceSource) -> None:
    # If yfinance leaks a future bar past `end`, filter() must drop it.
    mock_t = MagicMock()
    mock_t.history.return_value = _ohlcv_df(
        ["2024-01-02", "2024-01-09"],
        [100.0, 200.0],  # 2nd row > end
    )
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        df = await yfin.fetch_ohlcv("MSFT", start=date(2024, 1, 1), end=date(2024, 1, 7))

    assert df.height == 1
    assert df["date"][0] == date(2024, 1, 2)


async def test_fetch_ohlcv_pit_empty_returns_typed_empty_df(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.history.return_value = pd.DataFrame()
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        df = await yfin.fetch_ohlcv("BOGUS", start=date(2024, 1, 1), end=date(2024, 1, 31))

    assert df.height == 0
    # Schema is still well-formed so downstream Polars ops don't blow up.
    assert df.columns == ["date", "open", "high", "low", "close", "volume"]


# ===== Options =====


async def test_fetch_option_expirations(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.options = ["2026-01-17", "2026-02-21"]
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        exps = await yfin.fetch_option_expirations("AAPL", cache=False)
    assert exps == [date(2026, 1, 17), date(2026, 2, 21)]


def _option_df(strikes: list[float], in_the_money: list[bool]) -> pd.DataFrame:
    n = len(strikes)
    return pd.DataFrame(
        {
            "contractSymbol": [f"AAPL26011{i}C{int(s * 1000):08d}" for i, s in enumerate(strikes)],
            "strike": strikes,
            "lastPrice": [5.0] * n,
            "bid": [4.8] * n,
            "ask": [5.2] * n,
            "volume": [1234] * n,
            "openInterest": [9876] * n,
            "impliedVolatility": [0.32] * n,
            "inTheMoney": in_the_money,
        }
    )


async def test_fetch_option_chain(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.option_chain.return_value = SimpleNamespace(
        calls=_option_df([180.0, 185.0], [True, False]),
        puts=_option_df([175.0], [False]),
    )
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        chain = await yfin.fetch_option_chain("AAPL", date(2026, 1, 17), cache=False)

    assert isinstance(chain, OptionChain)
    assert chain.ticker == "AAPL"
    assert chain.expiration == date(2026, 1, 17)
    assert len(chain.calls) == 2
    assert len(chain.puts) == 1
    assert isinstance(chain.calls[0], OptionContract)
    assert chain.calls[0].strike == 180.0
    assert chain.calls[0].in_the_money is True
    assert chain.put_call_volume_ratio == pytest.approx(1234 / (1234 * 2))


async def test_fetch_option_chain_handles_nan(yfin: YFinanceSource) -> None:
    df = _option_df([180.0], [True])
    df.loc[0, "impliedVolatility"] = float("nan")
    df.loc[0, "volume"] = float("nan")
    mock_t = MagicMock()
    mock_t.option_chain.return_value = SimpleNamespace(calls=df, puts=pd.DataFrame())
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        chain = await yfin.fetch_option_chain("AAPL", date(2026, 1, 17), cache=False)
    assert chain.calls[0].implied_volatility is None
    assert chain.calls[0].volume is None


# ===== Earnings =====


async def test_fetch_earnings_dates(yfin: YFinanceSource) -> None:
    df = pd.DataFrame(
        {
            "EPS Estimate": [1.50, 1.62],
            "Reported EPS": [1.65, None],
            "Surprise(%)": [10.0, None],
        },
        index=pd.DatetimeIndex(["2026-01-25", "2026-04-25"], name="Earnings Date"),
    )
    mock_t = MagicMock()
    mock_t.get_earnings_dates.return_value = df
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        cal = await yfin.fetch_earnings_dates("AAPL", limit=12, cache=False)

    assert isinstance(cal, EarningsCalendar)
    assert len(cal.events) == 2
    assert cal.events[0].date == date(2026, 1, 25)
    assert cal.events[0].eps_estimate == 1.50
    assert cal.events[0].eps_actual == 1.65
    assert cal.events[0].surprise_pct == 10.0
    assert cal.events[1].eps_actual is None
    assert cal.events[1].surprise_pct is None


# ===== Company info =====


async def test_fetch_company_info(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.info = {
        "longName": "Apple Inc.",
        "sector": "Technology",
        "industry": "Consumer Electronics",
        "marketCap": 3_500_000_000_000,
        "currency": "USD",
        "country": "United States",
        "irrelevantField": "ignored",
    }
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        info = await yfin.fetch_company_info("AAPL", cache=False)

    assert isinstance(info, CompanyInfo)
    assert info.long_name == "Apple Inc."
    assert info.sector == "Technology"
    assert info.market_cap == 3_500_000_000_000
    assert info.currency == "USD"


# ===== SPEC §5 convenience =====


async def test_fetch_vix_uses_VIX_symbol(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.history.return_value = _ohlcv_df(["2026-01-02"], [18.5])
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t) as factory:
        await yfin.fetch_vix(cache=False)
    factory.assert_called_once_with("^VIX")


async def test_fetch_dxy_uses_DXY_symbol(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.history.return_value = _ohlcv_df(["2026-01-02"], [104.5])
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t) as factory:
        await yfin.fetch_dxy(cache=False)
    factory.assert_called_once_with("DX-Y.NYB")


# ===== Retry behavior =====


async def test_retries_on_requests_connection_error(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.history.side_effect = [
        requests.exceptions.ConnectionError("boom"),
        _ohlcv_df(["2026-01-02"], [101.0]),
    ]
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        hist = await yfin.fetch_history("AAPL", cache=False)
    assert hist.latest_close == 101.0
    assert mock_t.history.call_count == 2


async def test_does_not_retry_on_404(yfin: YFinanceSource) -> None:
    response = requests.models.Response()
    response.status_code = 404
    err = requests.exceptions.HTTPError("not found", response=response)
    mock_t = MagicMock()
    mock_t.history.side_effect = err
    with (
        patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t),
        pytest.raises(SourceError),
    ):
        await yfin.fetch_history("AAPL", cache=False)
    assert mock_t.history.call_count == 1  # no retry on 4xx


# ===== EPS trend (analyst consensus evolution) =====


def _eps_trend_df(current: float, ago_90: float) -> pd.DataFrame:
    """Build a minimal eps_trend DataFrame. yfinance index = period code."""
    return pd.DataFrame(
        {
            "current": [current, current * 1.05, current * 4, current * 4.3],
            "7daysAgo": [current - 0.01, 0.0, 0.0, 0.0],
            "30daysAgo": [(current + ago_90) / 2, 0.0, 0.0, 0.0],
            "60daysAgo": [(current + ago_90) / 2, 0.0, 0.0, 0.0],
            "90daysAgo": [ago_90, ago_90 * 1.05, ago_90 * 4, ago_90 * 4.3],
        },
        index=["0q", "+1q", "0y", "+1y"],
    )


async def test_fetch_eps_trend_parses_current_quarter(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.eps_trend = _eps_trend_df(current=1.50, ago_90=1.35)
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        trend = await yfin.fetch_eps_trend("MSFT", cache=False)

    assert isinstance(trend, EpsTrend)
    assert trend.ticker == "MSFT"
    assert trend.current_q_estimate == pytest.approx(1.50)
    assert trend.current_q_estimate_90d_ago == pytest.approx(1.35)


async def test_fetch_eps_trend_empty_returns_nones(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.eps_trend = pd.DataFrame()
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        trend = await yfin.fetch_eps_trend("BOGUS", cache=False)

    assert trend.current_q_estimate is None
    assert trend.current_q_estimate_90d_ago is None


async def test_fetch_eps_trend_missing_0q_row_returns_nones(yfin: YFinanceSource) -> None:
    """If yfinance returns rows but no '0q' (current quarter), fall back to None."""
    df = pd.DataFrame(
        {"current": [5.80], "90daysAgo": [5.50]},
        index=["0y"],
    )
    mock_t = MagicMock()
    mock_t.eps_trend = df
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        trend = await yfin.fetch_eps_trend("NU", cache=False)

    assert trend.current_q_estimate is None


# ===== Earnings history (beats / misses) =====


async def test_fetch_earnings_history_parses_quarters(yfin: YFinanceSource) -> None:
    """yfinance's `surprisePercent` is the decimal fraction; we normalize to percentage."""
    df = pd.DataFrame(
        {
            "epsActual": [1.65, 1.50, 1.40, 1.20],
            "epsEstimate": [1.50, 1.55, 1.35, 1.18],
            "epsDifference": [0.15, -0.05, 0.05, 0.02],
            "surprisePercent": [0.10, -0.032, 0.037, 0.017],  # decimal, as yfinance returns
        },
        index=pd.DatetimeIndex(
            ["2026-01-25", "2025-10-25", "2025-07-25", "2025-04-25"],
            name="Quarter",
        ),
    )
    mock_t = MagicMock()
    mock_t.earnings_history = df
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        history = await yfin.fetch_earnings_history("MSFT", cache=False)

    assert isinstance(history, EarningsHistory)
    assert history.ticker == "MSFT"
    assert len(history.quarters) == 4
    # Most recent first
    assert history.latest is not None
    assert history.latest.quarter_date == date(2026, 1, 25)
    assert history.latest.eps_actual == pytest.approx(1.65)
    assert history.latest.eps_estimate == pytest.approx(1.50)
    # 0.10 decimal → 10.0 percent
    assert history.latest.surprise_pct == pytest.approx(10.0)


async def test_fetch_earnings_history_empty(yfin: YFinanceSource) -> None:
    mock_t = MagicMock()
    mock_t.earnings_history = pd.DataFrame()
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        history = await yfin.fetch_earnings_history("BOGUS", cache=False)
    assert history.quarters == []
    assert history.latest is None


# ===== Quarterly revenue (YoY) =====


async def test_fetch_quarterly_revenue_orders_newest_first(yfin: YFinanceSource) -> None:
    """quarterly_financials has dates as columns. Most recent first."""
    df = pd.DataFrame(
        {
            pd.Timestamp("2026-01-31"): [50_000_000_000, 5_000_000_000],
            pd.Timestamp("2025-10-31"): [48_000_000_000, 4_800_000_000],
            pd.Timestamp("2025-07-31"): [47_000_000_000, 4_700_000_000],
            pd.Timestamp("2025-04-30"): [45_000_000_000, 4_500_000_000],
            pd.Timestamp("2025-01-31"): [42_000_000_000, 4_200_000_000],
        },
        index=["Total Revenue", "Operating Income"],
    )
    mock_t = MagicMock()
    mock_t.quarterly_financials = df
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        rev = await yfin.fetch_quarterly_revenue("MSFT", cache=False)

    assert isinstance(rev, QuarterlyRevenue)
    assert len(rev.quarters) == 5
    assert rev.quarters[0] == (date(2026, 1, 31), 50_000_000_000.0)
    assert rev.quarters[4] == (date(2025, 1, 31), 42_000_000_000.0)

    # YoY: Q0 (50B) vs Q-4 (42B) → +19.05%
    assert rev.yoy_growth_pct == pytest.approx((50 - 42) / 42 * 100, rel=1e-3)


async def test_fetch_quarterly_revenue_no_total_revenue_row_returns_empty(
    yfin: YFinanceSource,
) -> None:
    df = pd.DataFrame(
        {pd.Timestamp("2026-01-31"): [100]},
        index=["Operating Income"],  # no Total Revenue
    )
    mock_t = MagicMock()
    mock_t.quarterly_financials = df
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        rev = await yfin.fetch_quarterly_revenue("BOGUS", cache=False)
    assert rev.quarters == []
    assert rev.yoy_growth_pct is None


async def test_fetch_quarterly_revenue_insufficient_history_returns_none_yoy(
    yfin: YFinanceSource,
) -> None:
    """A young ticker (e.g. NU IPO 2021 short history) may not have 5 quarters."""
    df = pd.DataFrame(
        {
            pd.Timestamp("2026-01-31"): [50_000_000_000],
            pd.Timestamp("2025-10-31"): [48_000_000_000],
        },
        index=["Total Revenue"],
    )
    mock_t = MagicMock()
    mock_t.quarterly_financials = df
    with patch("src.sources.yfinance_src.yf.Ticker", return_value=mock_t):
        rev = await yfin.fetch_quarterly_revenue("NU", cache=False)

    assert len(rev.quarters) == 2
    assert rev.yoy_growth_pct is None  # need Q0 + Q-4
