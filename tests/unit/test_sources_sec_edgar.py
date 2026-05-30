"""Unit tests for `src.sources.sec_edgar.SecEdgarSource`.

Network is never hit: `fetch_json` is monkeypatched to return canned payloads
keyed by endpoint (the authoritative `company_tickers.json` map and a
subject company's `submissions` JSON).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pytest_mock import MockerFixture
from src.sources.sec_edgar import (
    FORM_13D,
    FORM_13G,
    SecEdgarSource,
)

NOW = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)

_TICKERS_PAYLOAD = {
    "0": {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"},
    "1": {"cik_str": 1067983, "ticker": "BRK-B", "title": "BERKSHIRE HATHAWAY"},
}


def _submissions(forms_dates: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "filings": {
            "recent": {
                "form": [f for f, _ in forms_dates],
                "filingDate": [d for _, d in forms_dates],
                "accessionNumber": [f"acc-{i}" for i in range(len(forms_dates))],
            }
        }
    }


def _patch_fetch_json(mocker: MockerFixture, source: SecEdgarSource, submissions: dict) -> None:
    async def fake(client: Any, endpoint: str, params: Any = None, **kw: Any) -> Any:
        if endpoint == SecEdgarSource.TICKERS_ENDPOINT:
            return _TICKERS_PAYLOAD
        if endpoint.startswith("submissions/"):
            return submissions
        raise AssertionError(f"unexpected endpoint {endpoint}")

    mocker.patch.object(source, "fetch_json", side_effect=fake)


# ===== CIK resolution =====


@pytest.mark.asyncio
async def test_fetch_cik_maps_known_ticker(mocker: MockerFixture) -> None:
    source = SecEdgarSource()
    _patch_fetch_json(mocker, source, _submissions([]))
    async with source.client() as client:
        cik = await source.fetch_cik_for_ticker(client, "MSFT")
    assert cik == "0000789019"  # zero-padded to 10 digits


@pytest.mark.asyncio
async def test_fetch_cik_normalizes_share_class_dot(mocker: MockerFixture) -> None:
    source = SecEdgarSource()
    _patch_fetch_json(mocker, source, _submissions([]))
    async with source.client() as client:
        cik = await source.fetch_cik_for_ticker(client, "BRK.B")  # SEC uses BRK-B
    assert cik == "0001067983"


@pytest.mark.asyncio
async def test_fetch_cik_unknown_returns_none(mocker: MockerFixture) -> None:
    source = SecEdgarSource()
    _patch_fetch_json(mocker, source, _submissions([]))
    async with source.client() as client:
        cik = await source.fetch_cik_for_ticker(client, "ZZZZ")
    assert cik is None


# ===== fetch_recent_13d_13g =====


@pytest.mark.asyncio
async def test_unmapped_ticker_returns_unmapped_result(mocker: MockerFixture) -> None:
    source = SecEdgarSource()
    _patch_fetch_json(mocker, source, _submissions([]))
    result = await source.fetch_recent_13d_13g("ZZZZ", as_of=NOW)
    assert result.unmapped is True
    assert result.filings == []
    assert result.cik is None


@pytest.mark.asyncio
async def test_filters_to_tracked_forms_in_window(mocker: MockerFixture) -> None:
    source = SecEdgarSource()
    submissions = _submissions(
        [
            ("SC 13D", "2026-05-01"),  # in window, tracked
            ("SC 13G", "2026-04-15"),  # in window, tracked
            ("10-K", "2026-05-02"),  # not tracked
            ("SC 13G", "2025-01-01"),  # tracked but outside 90d window
        ]
    )
    _patch_fetch_json(mocker, source, submissions)

    result = await source.fetch_recent_13d_13g("MSFT", lookback_days=90, as_of=NOW)

    assert result.unmapped is False
    assert result.cik == "0000789019"
    forms = {f.form for f in result.filings}
    assert forms == {FORM_13D, FORM_13G}
    assert result.has_original_13d is True
    assert result.has_original_13g is True


@pytest.mark.asyncio
async def test_no_recent_filings_yields_empty(mocker: MockerFixture) -> None:
    source = SecEdgarSource()
    _patch_fetch_json(mocker, source, _submissions([("10-K", "2026-05-02")]))
    result = await source.fetch_recent_13d_13g("MSFT", as_of=NOW)
    assert result.unmapped is False
    assert result.filings == []
    assert result.has_any is False


@pytest.mark.asyncio
async def test_malformed_filing_date_is_skipped(mocker: MockerFixture) -> None:
    source = SecEdgarSource()
    _patch_fetch_json(
        mocker, source, _submissions([("SC 13D", "not-a-date"), ("SC 13G", "2026-05-01")])
    )
    result = await source.fetch_recent_13d_13g("MSFT", as_of=NOW)
    assert {f.form for f in result.filings} == {FORM_13G}
