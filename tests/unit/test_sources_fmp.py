"""Unit tests for FmpSource (historical earnings calendar)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import httpx
import pytest
import respx
from pydantic import SecretStr
from src.config import settings
from src.sources.fmp import FmpSource

FMP_URL_RE = r"https://financialmodelingprep\.com/api/v3/historical/earning_calendar/.*"


@pytest.fixture
def cache_dir(tmp_path, monkeypatch) -> Iterator[str]:
    monkeypatch.setattr(settings, "cache_dir", str(tmp_path))
    yield str(tmp_path)


@pytest.fixture
def fmp(cache_dir) -> Iterator[FmpSource]:
    src = FmpSource(api_key="test-key")
    src.config.retry_min_wait = 0.01
    src.config.retry_max_wait = 0.05
    yield src
    src.close()


async def test_fetch_earning_calendar_without_api_key_raises(cache_dir, monkeypatch) -> None:
    monkeypatch.setattr(settings, "fmp_api_key", SecretStr(""))
    src = FmpSource()
    try:
        with pytest.raises(ValueError, match="FMP_API_KEY"):
            await src.fetch_earning_calendar("MSFT", start=date(2024, 1, 1), end=date(2024, 1, 31))
    finally:
        src.close()


@respx.mock
async def test_fetch_earning_calendar_normalizes_rows(fmp: FmpSource) -> None:
    respx.get(url__regex=FMP_URL_RE).mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "date": "2024-01-30",
                    "symbol": "MSFT",
                    "eps": 2.93,
                    "epsEstimated": 2.78,
                    "revenue": 62_020_000_000,
                    "revenueEstimated": 61_116_000_000,
                    "time": "amc",
                },
            ],
        )
    )

    rows = await fmp.fetch_earning_calendar("MSFT", start=date(2024, 1, 1), end=date(2024, 1, 31))

    assert len(rows) == 1
    r = rows[0]
    assert r["reportedDate"] == date(2024, 1, 30)
    assert r["epsActual"] == pytest.approx(2.93)
    assert r["epsEstimated"] == pytest.approx(2.78)
    assert r["revenueActual"] == pytest.approx(62_020_000_000)
    # surprise = (2.93 - 2.78) / 2.78
    assert r["surpriseActual"] == pytest.approx(0.05395, abs=1e-4)


@respx.mock
async def test_fetch_earning_calendar_filters_out_of_window(fmp: FmpSource) -> None:
    respx.get(url__regex=FMP_URL_RE).mock(
        return_value=httpx.Response(
            200,
            json=[
                {"date": "2024-01-30", "eps": 2.93, "epsEstimated": 2.78},
                {"date": "2024-04-25", "eps": 2.45, "epsEstimated": 2.34},  # out
                {"date": "2023-10-24", "eps": 2.99, "epsEstimated": 2.65},  # out
            ],
        )
    )

    rows = await fmp.fetch_earning_calendar("MSFT", start=date(2024, 1, 1), end=date(2024, 1, 31))

    assert [r["reportedDate"] for r in rows] == [date(2024, 1, 30)]


@respx.mock
async def test_fetch_earning_calendar_surprise_none_when_estimate_missing(
    fmp: FmpSource,
) -> None:
    respx.get(url__regex=FMP_URL_RE).mock(
        return_value=httpx.Response(
            200,
            json=[
                {"date": "2024-01-30", "eps": 2.93, "epsEstimated": None},
            ],
        )
    )

    rows = await fmp.fetch_earning_calendar("MSFT", start=date(2024, 1, 1), end=date(2024, 1, 31))
    assert rows[0]["surpriseActual"] is None


@respx.mock
async def test_fetch_earning_calendar_passes_from_to_apikey(fmp: FmpSource) -> None:
    route = respx.get(url__regex=FMP_URL_RE).mock(return_value=httpx.Response(200, json=[]))
    await fmp.fetch_earning_calendar("MSFT", start=date(2024, 1, 1), end=date(2024, 6, 30))

    call = route.calls[0]
    assert "/v3/historical/earning_calendar/MSFT" in str(call.request.url)
    params = call.request.url.params
    assert params["from"] == "2024-01-01"
    assert params["to"] == "2024-06-30"
    assert params["apikey"] == "test-key"


@respx.mock
async def test_fetch_earning_calendar_empty_response_returns_empty(fmp: FmpSource) -> None:
    respx.get(url__regex=FMP_URL_RE).mock(return_value=httpx.Response(200, json=[]))
    rows = await fmp.fetch_earning_calendar("MSFT", start=date(2024, 1, 1), end=date(2024, 1, 31))
    assert rows == []
