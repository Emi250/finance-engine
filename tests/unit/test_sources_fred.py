"""Unit tests for FredSource."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import httpx
import pytest
import respx
from pydantic import SecretStr
from src.config import settings
from src.sources.fred import (
    FRED_SERIES_FOR_LAYER1,
    LAYER1_SOURCES_MAP,
    FredObservation,
    FredSeries,
    FredSource,
)

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"


@pytest.fixture
def cache_dir(tmp_path, monkeypatch) -> Iterator[str]:
    monkeypatch.setattr(settings, "cache_dir", str(tmp_path))
    yield str(tmp_path)


@pytest.fixture
def fred(cache_dir) -> Iterator[FredSource]:
    src = FredSource(api_key="test-key")
    src.config.retry_min_wait = 0.01
    src.config.retry_max_wait = 0.05
    yield src
    src.close()


# ===== SPEC mapping invariants =====


def test_layer1_sources_map_covers_all_six_spec_signals() -> None:
    assert set(LAYER1_SOURCES_MAP.keys()) == {
        "yield_curve_2s10s",
        "hy_spreads",
        "nfci",
        "ism_pmi",
        "vix",
        "dxy_trend",
    }


def test_fred_owns_exactly_three_signals() -> None:
    assert FRED_SERIES_FOR_LAYER1 == {
        "yield_curve_2s10s": "T10Y2Y",
        "hy_spreads": "BAMLH0A0HYM2",
        "nfci": "NFCI",
    }


def test_non_fred_signals_have_correct_sources() -> None:
    assert LAYER1_SOURCES_MAP["ism_pmi"][0] == "fmp"
    assert LAYER1_SOURCES_MAP["vix"] == ("yfinance", "^VIX")
    assert LAYER1_SOURCES_MAP["dxy_trend"] == ("yfinance", "DX-Y.NYB")


# ===== Constructor =====


def test_init_without_api_key_raises(cache_dir, monkeypatch) -> None:
    monkeypatch.setattr(settings, "fred_api_key", SecretStr(""))
    with pytest.raises(ValueError, match="FRED_API_KEY"):
        FredSource()


def test_init_with_explicit_api_key_overrides_settings(cache_dir, monkeypatch) -> None:
    monkeypatch.setattr(settings, "fred_api_key", SecretStr(""))
    src = FredSource(api_key="explicit-key")
    try:
        assert src._api_key == "explicit-key"
    finally:
        src.close()


# ===== Parsing =====


@respx.mock
async def test_fetch_series_parses_dot_as_none(fred: FredSource) -> None:
    respx.get(FRED_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "observations": [
                    {"date": "2026-01-01", "value": "0.50"},
                    {"date": "2026-01-02", "value": "."},
                    {"date": "2026-01-03", "value": "0.75"},
                ]
            },
        )
    )
    async with fred.client() as client:
        series = await fred.fetch_series(client, "T10Y2Y", cache=False)

    assert series.series_id == "T10Y2Y"
    assert len(series.observations) == 3
    assert series.observations[0] == FredObservation(date=date(2026, 1, 1), value=0.50)
    assert series.observations[1].value is None
    assert series.observations[2].value == 0.75


@respx.mock
async def test_fetch_series_handles_empty_observations(fred: FredSource) -> None:
    respx.get(FRED_URL).mock(return_value=httpx.Response(200, json={"observations": []}))
    async with fred.client() as client:
        series = await fred.fetch_series(client, "T10Y2Y", cache=False)
    assert series.observations == []


def test_latest_value_skips_missing() -> None:
    series = FredSeries(
        series_id="X",
        observations=[
            FredObservation(date=date(2026, 1, 1), value=1.0),
            FredObservation(date=date(2026, 1, 2), value=2.0),
            FredObservation(date=date(2026, 1, 3), value=None),
        ],
    )
    assert series.latest_value == 2.0


def test_latest_value_none_when_all_missing() -> None:
    series = FredSeries(
        series_id="X",
        observations=[FredObservation(date=date(2026, 1, 1), value=None)],
    )
    assert series.latest_value is None


# ===== Series ID routing for the 3 FRED-owned signals =====


@respx.mock
async def test_fetch_yield_curve_2s10s_hits_T10Y2Y(fred: FredSource) -> None:
    route = respx.get(FRED_URL).mock(return_value=httpx.Response(200, json={"observations": []}))
    async with fred.client() as client:
        await fred.fetch_yield_curve_2s10s(client, cache=False)
    assert route.calls[0].request.url.params["series_id"] == "T10Y2Y"


@respx.mock
async def test_fetch_hy_spreads_hits_BAMLH0A0HYM2(fred: FredSource) -> None:
    route = respx.get(FRED_URL).mock(return_value=httpx.Response(200, json={"observations": []}))
    async with fred.client() as client:
        await fred.fetch_hy_spreads(client, cache=False)
    assert route.calls[0].request.url.params["series_id"] == "BAMLH0A0HYM2"


@respx.mock
async def test_fetch_nfci_hits_NFCI(fred: FredSource) -> None:
    route = respx.get(FRED_URL).mock(return_value=httpx.Response(200, json={"observations": []}))
    async with fred.client() as client:
        await fred.fetch_nfci(client, cache=False)
    assert route.calls[0].request.url.params["series_id"] == "NFCI"


# ===== Query params =====


@respx.mock
async def test_fetch_series_sends_observation_start(fred: FredSource) -> None:
    route = respx.get(FRED_URL).mock(return_value=httpx.Response(200, json={"observations": []}))
    async with fred.client() as client:
        await fred.fetch_yield_curve_2s10s(client, observation_start=date(2025, 1, 15), cache=False)
    assert route.calls[0].request.url.params["observation_start"] == "2025-01-15"


@respx.mock
async def test_fetch_series_sends_api_key_and_json_format(fred: FredSource) -> None:
    route = respx.get(FRED_URL).mock(return_value=httpx.Response(200, json={"observations": []}))
    async with fred.client() as client:
        await fred.fetch_nfci(client, cache=False)
    params = route.calls[0].request.url.params
    assert params["api_key"] == "test-key"
    assert params["file_type"] == "json"
    assert params["sort_order"] == "asc"


# ===== Aggregate convenience =====


@respx.mock
async def test_fetch_all_fred_layer1_returns_three_series_in_parallel(
    fred: FredSource,
) -> None:
    respx.get(FRED_URL).mock(return_value=httpx.Response(200, json={"observations": []}))
    async with fred.client() as client:
        results = await fred.fetch_all_fred_layer1(client, cache=False)
    assert set(results.keys()) == {"yield_curve_2s10s", "hy_spreads", "nfci"}
    for series in results.values():
        assert isinstance(series, FredSeries)


# ===== ALFRED (PIT) =====


@respx.mock
async def test_fetch_observations_alfred_sends_realtime_window(fred: FredSource) -> None:
    route = respx.get(FRED_URL).mock(return_value=httpx.Response(200, json={"observations": []}))
    await fred.fetch_observations_alfred(series_id="DGS10", realtime_end=date(2024, 1, 7))

    params = route.calls[0].request.url.params
    assert params["series_id"] == "DGS10"
    assert params["realtime_start"] == "1776-07-04"
    assert params["realtime_end"] == "2024-01-07"
    assert params["api_key"] == "test-key"
    assert params["file_type"] == "json"
    assert params["sort_order"] == "asc"


@respx.mock
async def test_fetch_observations_alfred_parses_vintage_rows(fred: FredSource) -> None:
    respx.get(FRED_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "observations": [
                    {
                        "date": "2023-12-01",
                        "value": "4.10",
                        "realtime_start": "2023-12-05",
                        "realtime_end": "2024-01-04",
                    },
                    {
                        "date": "2023-12-01",
                        "value": "4.12",
                        "realtime_start": "2024-01-05",
                        "realtime_end": "9999-12-31",
                    },
                    {
                        "date": "2023-12-25",
                        "value": ".",
                        "realtime_start": "2023-12-29",
                        "realtime_end": "9999-12-31",
                    },
                ]
            },
        )
    )
    rows = await fred.fetch_observations_alfred(series_id="DGS10", realtime_end=date(2024, 1, 7))

    assert len(rows) == 3
    # First two rows are revisions of the same observation date.
    assert rows[0]["date"] == date(2023, 12, 1)
    assert rows[0]["value"] == 4.10
    assert rows[0]["realtime_start"] == date(2023, 12, 5)
    assert rows[0]["realtime_end"] == date(2024, 1, 4)
    assert rows[1]["realtime_start"] == date(2024, 1, 5)
    assert rows[1]["value"] == 4.12
    # FRED's "." sentinel maps to None.
    assert rows[2]["value"] is None
    assert rows[2]["date"] == date(2023, 12, 25)


@respx.mock
async def test_fetch_observations_alfred_returns_empty_when_no_rows(fred: FredSource) -> None:
    respx.get(FRED_URL).mock(return_value=httpx.Response(200, json={"observations": []}))
    rows = await fred.fetch_observations_alfred(series_id="NFCI", realtime_end=date(2024, 1, 7))
    assert rows == []
