"""Unit tests for GoogleTrendsSource (pytrends async wrapper)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import requests
from src.sources.base import SourceError
from src.sources.google_trends import GoogleTrendsSource, TrendSeries

# ===== TrendSeries percentile math =====


def test_latest_percentile_with_clear_high() -> None:
    """100 is strictly above 0..50 → percentile 100."""
    ts = TrendSeries(
        ticker="X",
        keyword="X stock",
        weekly_values=[float(i) for i in range(51)] + [100.0],
    )
    assert ts.latest_percentile == 100.0


def test_latest_percentile_with_clear_low() -> None:
    """0 is strictly below 1..50 → percentile 0."""
    ts = TrendSeries(
        ticker="X",
        keyword="X stock",
        weekly_values=[float(i) for i in range(1, 52)] + [0.0],
    )
    assert ts.latest_percentile == 0.0


def test_latest_percentile_empty_series_returns_none() -> None:
    assert TrendSeries(ticker="X", keyword="X stock", weekly_values=[]).latest_percentile is None


def test_latest_percentile_single_point_returns_none() -> None:
    assert (
        TrendSeries(ticker="X", keyword="X stock", weekly_values=[50.0]).latest_percentile is None
    )


# ===== Source retry/backoff =====


@pytest.mark.asyncio
async def test_fetch_propagates_source_error_after_retry_exhaustion(tmp_path, monkeypatch) -> None:
    """A persistent 429-style failure ends in SourceError, not a hang."""
    monkeypatch.setattr("src.config.settings.cache_dir", str(tmp_path))
    source = GoogleTrendsSource()
    # Shrink the retry window so the test doesn't actually wait 5+15+30s.
    source.config = source.config.model_copy(
        update={"retry_attempts": 2, "retry_min_wait": 0.01, "retry_max_wait": 0.02}
    )

    def boom(*args: object, **kwargs: object) -> list[float]:
        raise requests.exceptions.ConnectionError("simulated 429")

    with (
        patch.object(GoogleTrendsSource, "_raw_interest_over_time", side_effect=boom),
        pytest.raises(SourceError),
    ):
        await source.fetch_interest_over_time("MSFT", cache=False)


@pytest.mark.asyncio
async def test_successful_fetch_caches_values(tmp_path, monkeypatch) -> None:
    """A success path returns a TrendSeries and caches the values."""
    monkeypatch.setattr("src.config.settings.cache_dir", str(tmp_path))
    source = GoogleTrendsSource()

    calls = {"n": 0}

    def fake(_keyword: str, _window: str) -> list[float]:
        calls["n"] += 1
        return [10.0, 20.0, 30.0]

    with patch.object(GoogleTrendsSource, "_raw_interest_over_time", side_effect=fake):
        first = await source.fetch_interest_over_time("MSFT")
        second = await source.fetch_interest_over_time("MSFT")

    assert isinstance(first, TrendSeries)
    assert first.weekly_values == [10.0, 20.0, 30.0]
    assert second.weekly_values == [10.0, 20.0, 30.0]
    assert calls["n"] == 1  # second call hit the cache


def test_is_retryable_recognizes_pytrends_errors() -> None:
    """Mock pytrends-style exception → retryable."""
    source = GoogleTrendsSource()

    class ResponseError(Exception):
        pass

    assert source._is_retryable(ResponseError("rate limit")) is True
    assert source._is_retryable(requests.exceptions.ConnectionError("net")) is True
    assert source._is_retryable(ValueError("totally unrelated")) is False


# ===== PIT overload: keyword + [start, end] =====


@pytest.mark.asyncio
async def test_fetch_interest_pit_overload_builds_isoformat_timeframe(
    tmp_path, monkeypatch
) -> None:
    """PIT call (keyword/start/end) maps to pytrends `timeframe="YYYY-MM-DD YYYY-MM-DD"`."""
    from datetime import date

    monkeypatch.setattr("src.config.settings.cache_dir", str(tmp_path))
    source = GoogleTrendsSource()

    captured: dict[str, str] = {}

    def fake(keyword: str, timeframe: str) -> list[float]:
        captured["keyword"] = keyword
        captured["timeframe"] = timeframe
        return [10.0, 20.0]

    with patch.object(GoogleTrendsSource, "_raw_interest_over_time", side_effect=fake):
        series = await source.fetch_interest_over_time(
            keyword="MSFT",
            start=date(2023, 10, 10),
            end=date(2024, 1, 7),
            cache=False,
        )

    # `keyword` is forwarded verbatim — no "<TICKER> stock" decoration.
    assert captured["keyword"] == "MSFT"
    # Timeframe must use exact ISO dates so pytrends never pulls the in-progress week.
    assert captured["timeframe"] == "2023-10-10 2024-01-07"
    assert isinstance(series, TrendSeries)
    assert series.ticker == "MSFT"
    assert series.keyword == "MSFT"
    assert series.weekly_values == [10.0, 20.0]


@pytest.mark.asyncio
async def test_fetch_interest_requires_ticker_or_keyword() -> None:
    source = GoogleTrendsSource()
    with pytest.raises(TypeError, match="ticker.*keyword"):
        await source.fetch_interest_over_time()
