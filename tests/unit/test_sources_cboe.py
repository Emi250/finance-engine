"""Unit tests for CboeSource (daily equity put/call ratio)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import httpx
import pytest
import respx
from src.config import settings
from src.sources.cboe import CboeSource

CSV_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/EQUITY_pc.csv"


@pytest.fixture
def cache_dir(tmp_path, monkeypatch) -> Iterator[str]:
    monkeypatch.setattr(settings, "cache_dir", str(tmp_path))
    yield str(tmp_path)


@pytest.fixture
def cboe(cache_dir) -> Iterator[CboeSource]:
    src = CboeSource()
    src.config.retry_min_wait = 0.01
    src.config.retry_max_wait = 0.05
    yield src
    src.close()


_CSV_BASIC = "DATE,RATIO\n2024-01-02,0.85\n2024-01-03,0.92\n2024-01-09,0.78\n"


@respx.mock
async def test_fetch_putcall_daily_parses_basic_csv(cboe: CboeSource) -> None:
    respx.get(CSV_URL).mock(return_value=httpx.Response(200, text=_CSV_BASIC))

    rows = await cboe.fetch_putcall_daily(start=date(2024, 1, 1), end=date(2024, 1, 8))

    assert len(rows) == 2
    assert rows[0] == {"date": date(2024, 1, 2), "ratio": 0.85}
    assert rows[1] == {"date": date(2024, 1, 3), "ratio": 0.92}


@respx.mock
async def test_fetch_putcall_daily_returns_oldest_first(cboe: CboeSource) -> None:
    csv = "DATE,RATIO\n2024-01-09,0.78\n2024-01-02,0.85\n2024-01-03,0.92\n"
    respx.get(CSV_URL).mock(return_value=httpx.Response(200, text=csv))

    rows = await cboe.fetch_putcall_daily(start=date(2024, 1, 1), end=date(2024, 1, 31))

    assert [r["date"] for r in rows] == [
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 9),
    ]


@respx.mock
async def test_fetch_putcall_daily_filters_inclusive_window(cboe: CboeSource) -> None:
    respx.get(CSV_URL).mock(return_value=httpx.Response(200, text=_CSV_BASIC))

    rows = await cboe.fetch_putcall_daily(start=date(2024, 1, 3), end=date(2024, 1, 9))

    # start and end are both inclusive.
    assert [r["date"] for r in rows] == [date(2024, 1, 3), date(2024, 1, 9)]


@respx.mock
async def test_fetch_putcall_daily_handles_pc_ratio_column_variant(cboe: CboeSource) -> None:
    csv = "Date,Call Volume,Put Volume,P/C Ratio\n2024-01-02,1000,850,0.85\n"
    respx.get(CSV_URL).mock(return_value=httpx.Response(200, text=csv))

    rows = await cboe.fetch_putcall_daily(start=date(2024, 1, 1), end=date(2024, 1, 31))
    assert rows == [{"date": date(2024, 1, 2), "ratio": 0.85}]


@respx.mock
async def test_fetch_putcall_daily_skips_malformed_rows(cboe: CboeSource) -> None:
    csv = (
        "DATE,RATIO\n"
        "2024-01-02,0.85\n"
        "not-a-date,0.99\n"  # bad date
        "2024-01-03,not-a-float\n"  # bad ratio
        "2024-01-04,0.91\n"
    )
    respx.get(CSV_URL).mock(return_value=httpx.Response(200, text=csv))

    rows = await cboe.fetch_putcall_daily(start=date(2024, 1, 1), end=date(2024, 1, 31))
    assert [r["date"] for r in rows] == [date(2024, 1, 2), date(2024, 1, 4)]


@respx.mock
async def test_fetch_putcall_daily_caches_csv_across_calls(cboe: CboeSource) -> None:
    route = respx.get(CSV_URL).mock(return_value=httpx.Response(200, text=_CSV_BASIC))

    await cboe.fetch_putcall_daily(start=date(2024, 1, 1), end=date(2024, 1, 31))
    await cboe.fetch_putcall_daily(start=date(2024, 1, 1), end=date(2024, 1, 31))

    # Second call short-circuited by cache.
    assert route.call_count == 1
