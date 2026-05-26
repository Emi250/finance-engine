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
    OptionChain,
    OptionContract,
    PriceHistory,
    PricePoint,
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
