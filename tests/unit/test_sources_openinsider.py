"""Unit tests for OpenInsiderSource.

HTML fixtures live in `tests/fixtures/openinsider/` and were downloaded from
the real openinsider.com screener for AAPL / NVDA / MELI. They cover the full
trade-type variety we care about (P, S, S-OE) across mega-cap and mid-cap
issuers. Network is fully mocked via respx — tests are deterministic and
offline.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import httpx
import pytest
import respx
from src.config import settings
from src.sources.openinsider import (
    InsiderTransaction,
    OpenInsiderSource,
    _normalize_trade_type,
    _parse_date,
    _parse_money,
    _parse_signed_int,
)

SCREENER_URL = "http://openinsider.com/screener"
FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "openinsider"


def _fixture(name: str) -> str:
    return (FIXTURES_DIR / name).read_text(encoding="utf-8")


@pytest.fixture
def cache_dir(tmp_path, monkeypatch) -> Iterator[str]:
    monkeypatch.setattr(settings, "cache_dir", str(tmp_path))
    yield str(tmp_path)


@pytest.fixture
def source(cache_dir) -> Iterator[OpenInsiderSource]:
    src = OpenInsiderSource()
    src.config.retry_min_wait = 0.01
    src.config.retry_max_wait = 0.05
    yield src
    src.close()


# ===== Pure helpers =====


class TestParseDate:
    def test_date_only(self) -> None:
        assert _parse_date("2026-02-27") == date(2026, 2, 27)

    def test_datetime_with_time(self) -> None:
        assert _parse_date("2026-03-02 17:18:08") == date(2026, 3, 2)

    def test_invalid_raises(self) -> None:
        with pytest.raises(ValueError):
            _parse_date("not-a-date")


class TestParseMoney:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("$290.00", 290.00),
            ("+$100,079", 100079.0),
            ("-$1,713,778", -1713778.0),
            ("$1,755.77", 1755.77),
            ("", 0.0),
            ("+", 0.0),
            ("-", 0.0),
        ],
    )
    def test_variants(self, raw: str, expected: float) -> None:
        assert _parse_money(raw) == expected


class TestParseSignedInt:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("+57", 57),
            ("-1,274", -1274),
            ("38,713", 38713),
            ("-845", -845),
            ("", 0),
        ],
    )
    def test_variants(self, raw: str, expected: int) -> None:
        assert _parse_signed_int(raw) == expected


class TestNormalizeTradeType:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("P - Purchase", "P"),
            ("S - Sale", "S"),
            ("S - Sale+OE", "S-OE"),
            ("A - Award", "A"),
            ("F - Tax", "F"),
            ("D - Sale to Issuer", "D"),
            ("G - Gift", "G"),
            ("", ""),
            # Unknown description falls back to leading code
            ("X - Mystery Filing", "X"),
            # No separator: keep raw
            ("WeirdOne", "WeirdOne"),
        ],
    )
    def test_variants(self, raw: str, expected: str) -> None:
        assert _normalize_trade_type(raw) == expected


# ===== Parsing real fixtures =====


def test_parse_aapl_fixture(source: OpenInsiderSource) -> None:
    """AAPL fixture has 5 rows, all sales (S and S-OE)."""
    txs = source._parse("AAPL", _fixture("AAPL.html"))

    assert len(txs) == 5
    assert all(isinstance(t, InsiderTransaction) for t in txs)
    assert all(t.ticker == "AAPL" for t in txs)
    assert {t.transaction_type for t in txs} == {"S", "S-OE"}
    # All sales → negative shares & negative value
    assert all(t.shares < 0 for t in txs)
    assert all(t.value_usd < 0 for t in txs)


def test_parse_nvda_fixture_has_twenty_sales(source: OpenInsiderSource) -> None:
    txs = source._parse("NVDA", _fixture("NVDA.html"))
    assert len(txs) == 20
    assert all(t.ticker == "NVDA" for t in txs)
    assert {t.transaction_type for t in txs} == {"S"}


def test_parse_meli_fixture_has_all_three_trade_types(
    source: OpenInsiderSource,
) -> None:
    """MELI fixture is the variety pack: includes a P (purchase)."""
    txs = source._parse("MELI", _fixture("MELI.html"))

    assert len(txs) == 4
    assert {t.transaction_type for t in txs} == {"P", "S", "S-OE"}

    purchase = next(t for t in txs if t.transaction_type == "P")
    assert purchase.shares > 0
    assert purchase.value_usd > 0
    assert purchase.insider_name == "Melamud Marcelo"
    assert purchase.price == pytest.approx(1755.77)


def test_parse_returns_transactions_sorted_ascending_by_date(
    source: OpenInsiderSource,
) -> None:
    txs = source._parse("NVDA", _fixture("NVDA.html"))
    dates = [t.date for t in txs]
    assert dates == sorted(dates)


def test_parse_preserves_role_string_verbatim(source: OpenInsiderSource) -> None:
    """Title cells can contain ' - ' — must not be confused with Trade Type parsing."""
    txs = source._parse("MELI", _fixture("MELI.html"))
    purchase = next(t for t in txs if t.transaction_type == "P")
    assert purchase.role == "SVP - Chief Accounting Officer"


def test_parse_no_table_returns_empty(source: OpenInsiderSource) -> None:
    assert source._parse("AAAA", "<html><body><p>no table</p></body></html>") == []


def test_parse_malformed_row_is_skipped(source: OpenInsiderSource) -> None:
    """A row with too few cells must not crash the whole fetch."""
    html = """
    <table class="tinytable"><tbody>
        <tr><td>only</td><td>two cells</td></tr>
        <tr>
            <td></td>
            <td>2026-01-15 12:00:00</td><td>2026-01-14</td><td>AAPL</td>
            <td>Cook Timothy D</td><td>CEO</td>
            <td>P - Purchase</td><td>$190.00</td><td>+100</td>
            <td>1000</td><td>+10%</td><td>+$19,000</td>
        </tr>
    </tbody></table>
    """
    txs = source._parse("AAPL", html)
    assert len(txs) == 1
    assert txs[0].insider_name == "Cook Timothy D"


# ===== HTTP integration via respx =====


@respx.mock
async def test_fetch_insider_transactions_hits_screener_with_correct_params(
    source: OpenInsiderSource,
) -> None:
    route = respx.get(SCREENER_URL).mock(
        return_value=httpx.Response(200, text=_fixture("MELI.html"))
    )
    async with source.client() as client:
        txs = await source.fetch_insider_transactions(client, "meli", days_back=180, cache=False)

    assert len(txs) == 4
    request = route.calls[0].request
    assert request.url.params["s"] == "MELI"  # uppercased
    assert request.url.params["fd"] == "180"
    assert request.url.params["xp"] == "1"
    assert request.url.params["xs"] == "1"


@respx.mock
async def test_fetch_insider_transactions_uses_cache_on_second_call(
    source: OpenInsiderSource,
) -> None:
    route = respx.get(SCREENER_URL).mock(
        return_value=httpx.Response(200, text=_fixture("AAPL.html"))
    )
    async with source.client() as client:
        first = await source.fetch_insider_transactions(client, "AAPL", days_back=90)
        second = await source.fetch_insider_transactions(client, "AAPL", days_back=90)

    assert route.call_count == 1
    assert len(first) == len(second) == 5
    # Cached payload round-trips through JSON → Pydantic, preserving values
    assert first[0].model_dump() == second[0].model_dump()


@respx.mock
async def test_fetch_insider_transactions_bypasses_cache_when_cache_false(
    source: OpenInsiderSource,
) -> None:
    route = respx.get(SCREENER_URL).mock(
        return_value=httpx.Response(200, text=_fixture("AAPL.html"))
    )
    async with source.client() as client:
        await source.fetch_insider_transactions(client, "AAPL", cache=False)
        await source.fetch_insider_transactions(client, "AAPL", cache=False)

    assert route.call_count == 2


@respx.mock
async def test_fetch_insider_transactions_retries_on_5xx(
    source: OpenInsiderSource,
) -> None:
    route = respx.get(SCREENER_URL).mock(
        side_effect=[
            httpx.Response(503, text="bad"),
            httpx.Response(200, text=_fixture("MELI.html")),
        ]
    )
    async with source.client() as client:
        txs = await source.fetch_insider_transactions(client, "MELI", cache=False)

    assert route.call_count == 2
    assert len(txs) == 4


@respx.mock
async def test_fetch_insider_transactions_does_not_retry_on_404(
    source: OpenInsiderSource,
) -> None:
    from src.sources.base import SourceError

    route = respx.get(SCREENER_URL).mock(return_value=httpx.Response(404))
    async with source.client() as client:
        with pytest.raises(SourceError):
            await source.fetch_insider_transactions(client, "ZZZZ", cache=False)

    assert route.call_count == 1


@respx.mock
async def test_fetch_insider_transactions_empty_table_returns_empty_list(
    source: OpenInsiderSource,
) -> None:
    respx.get(SCREENER_URL).mock(
        return_value=httpx.Response(
            200,
            text="<html><body><table class='tinytable'><tbody></tbody></table></body></html>",
        )
    )
    async with source.client() as client:
        txs = await source.fetch_insider_transactions(client, "NOPE", cache=False)
    assert txs == []


# ===== Config invariants =====


def test_source_config_defaults(source: OpenInsiderSource) -> None:
    assert source.config.name == "openinsider"
    assert source.config.default_cache_ttl_seconds == 24 * 60 * 60
    assert source.config.rate_limit_per_second == 1.0
