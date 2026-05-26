"""OpenInsider source — insider trading transactions via HTML scraping.

OpenInsider (openinsider.com) aggregates SEC Form 4 filings — every purchase,
sale, gift, and tax-withholding event by corporate insiders (officers,
directors, 10%-owners). There is no public API, so we scrape the screener
HTML table. Per SPEC §6 this feeds the Layer 2 `smart_money` pillar,
specifically the `insider_cluster_buying` signal (3+ insider buys / 90d).

Method:
- `fetch_insider_transactions(client, ticker, days_back=90)` → list of
  `InsiderTransaction`, sorted ASC by trade date (oldest first).

Design notes:
- `AbstractSource.fetch_json` assumes JSON, so we GET HTML directly via the
  injected `httpx.AsyncClient` wrapped in `self.run_with_retry(...)` for
  retry/backoff, and cache the parsed result manually. Same pattern as
  `yfinance_src._run_blocking`.
- HTML is parsed with **selectolax** (C-based, ~10x bs4). The screener's
  table has `class="tinytable"` with a stable column layout — but we still
  tolerate missing/malformed cells: a single bad row is skipped, never
  raised, so one weird SEC filing can't kill the whole fetch.
- Trade Type is normalized from "S - Sale+OE" / "P - Purchase" / etc. into
  compact codes (`P`, `S`, `S-OE`, `A`, `F`, `D`, `G`). Downstream scoring
  uses `tt in {"P"}` for buys and `tt.startswith("S")` for sells.
- Rate limit: 1 req/s (OpenInsider is a free public service — respect it).
- Cache TTL: 24h. SEC filings have a multi-day reporting lag (Form 4 is due
  within 2 business days of trade); intraday refreshes would be wasted.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Final

import httpx
from pydantic import BaseModel
from selectolax.parser import HTMLParser, Node

from src.sources.base import AbstractSource, SourceConfig

# ===== Constants =====

# Trade Type description suffix → compact code. Any description not listed
# falls back to the leading single-letter code from the raw cell.
_TRADE_TYPE_DESCRIPTION_TO_CODE: Final[dict[str, str]] = {
    "Purchase": "P",
    "Sale": "S",
    "Sale+OE": "S-OE",
    "Award": "A",
    "Tax": "F",
    "Sale to Issuer": "D",
    "Gift": "G",
}

# Column indices in the openinsider screener table (single-ticker view).
# Header order: X, Filing Date, Trade Date, Ticker, Insider Name, Title,
# Trade Type, Price, Qty, Owned, ΔOwn, Value, 1d, 1w, 1m, 6m.
_COL_FILING_DATE: Final[int] = 1
_COL_TRADE_DATE: Final[int] = 2
_COL_TICKER: Final[int] = 3
_COL_INSIDER_NAME: Final[int] = 4
_COL_TITLE: Final[int] = 5
_COL_TRADE_TYPE: Final[int] = 6
_COL_PRICE: Final[int] = 7
_COL_QTY: Final[int] = 8
_COL_VALUE: Final[int] = 11
_MIN_COLS: Final[int] = 12  # everything up to and including Value


# ===== Models =====


class InsiderTransaction(BaseModel):
    """A single Form-4 transaction row from OpenInsider.

    `shares` and `value_usd` are signed (positive for buys, negative for
    sells/gifts/tax). `transaction_type` is the compact code (see module
    docstring); `role` is the raw "Title" cell, unparsed.
    """

    ticker: str
    filing_date: date
    date: date  # trade date — the economic event timestamp
    insider_name: str
    role: str
    transaction_type: str
    shares: int
    price: float
    value_usd: float


# ===== Source =====


class OpenInsiderSource(AbstractSource):
    """Async OpenInsider scraper. No API key required."""

    BASE_URL = "http://openinsider.com"
    SCREENER_PATH = "/screener"

    def __init__(self) -> None:
        config = SourceConfig(
            name="openinsider",
            base_url=self.BASE_URL,
            default_cache_ttl_seconds=24 * 60 * 60,  # 24h — Form 4 lag is ~2d
            rate_limit_per_second=1.0,  # be respectful: free public service
            timeout_seconds=30.0,
            retry_attempts=3,
            retry_min_wait=2.0,
            retry_max_wait=10.0,
        )
        super().__init__(config)

    async def fetch_recent_transactions(
        self,
        ticker: str,
        lookback_days: int = 90,
        *,
        cache: bool = True,
    ) -> list[InsiderTransaction]:
        """Convenience wrapper around `fetch_insider_transactions`.

        Owns the `httpx.AsyncClient` lifecycle so callers that don't
        already hold one (the FastAPI route, Layer 2 aggregator) can hit
        OpenInsider with a single `await`. Internally delegates to
        `fetch_insider_transactions`.
        """
        async with self.client() as client:
            return await self.fetch_insider_transactions(
                client, ticker, days_back=lookback_days, cache=cache
            )

    async def fetch_insider_transactions(
        self,
        client: httpx.AsyncClient,
        ticker: str,
        days_back: int = 90,
        *,
        cache: bool = True,
    ) -> list[InsiderTransaction]:
        """Scrape OpenInsider for insider transactions on `ticker`.

        Returns a list sorted ASC by trade date (oldest first). Tickers with
        no recent filings return `[]` rather than raising — that's a legitimate
        state (small caps, frozen insiders).
        """
        params: dict[str, str | int] = {
            "s": ticker.upper(),
            "fd": days_back,
            "xp": 1,  # include purchases
            "xs": 1,  # include sales
            "sortcol": 0,
            "cnt": 100,
            "page": 1,
        }

        cache_key = self._cache_key("insider_transactions", {"t": ticker.upper(), "fd": days_back})
        if cache:
            cached = self.cache_get(cache_key)
            if cached is not None:
                self.logger.debug("source_cache_hit", op="insider_transactions", ticker=ticker)
                return [InsiderTransaction.model_validate(r) for r in cached]

        await self._limiter.acquire()

        async def _op() -> str:
            self.logger.info("source_fetch_start", op="insider_transactions", ticker=ticker)
            response = await client.get(self.SCREENER_PATH, params=params)
            response.raise_for_status()
            self.logger.info(
                "source_fetch_ok",
                op="insider_transactions",
                ticker=ticker,
                status=response.status_code,
            )
            return response.text

        html = await self.run_with_retry(_op, op_name=f"insider_transactions({ticker})")
        transactions = self._parse(ticker.upper(), html)

        if cache:
            self.cache_set(cache_key, [t.model_dump(mode="json") for t in transactions])
        return transactions

    # ===== Parsing =====

    def _parse(self, ticker: str, html: str) -> list[InsiderTransaction]:
        """Parse the screener page → list of transactions (ASC by trade date)."""
        tree = HTMLParser(html)
        table = tree.css_first("table.tinytable")
        if table is None:
            self.logger.warning("openinsider_no_table", ticker=ticker)
            return []

        transactions: list[InsiderTransaction] = []
        for row in table.css("tbody tr"):
            parsed = self._parse_row(ticker, row)
            if parsed is not None:
                transactions.append(parsed)

        transactions.sort(key=lambda t: t.date)
        return transactions

    def _parse_row(self, ticker: str, row: Node) -> InsiderTransaction | None:
        """Parse a single `<tr>`. Returns None for malformed rows."""
        cells = row.css("td")
        if len(cells) < _MIN_COLS:
            return None

        try:
            filing_raw = cells[_COL_FILING_DATE].text(strip=True)
            trade_raw = cells[_COL_TRADE_DATE].text(strip=True)
            row_ticker = cells[_COL_TICKER].text(strip=True).upper()
            insider_name = cells[_COL_INSIDER_NAME].text(strip=True)
            role = cells[_COL_TITLE].text(strip=True)
            trade_type_raw = cells[_COL_TRADE_TYPE].text(strip=True)
            price_raw = cells[_COL_PRICE].text(strip=True)
            qty_raw = cells[_COL_QTY].text(strip=True)
            value_raw = cells[_COL_VALUE].text(strip=True)

            if not filing_raw or not trade_raw or not insider_name:
                return None

            return InsiderTransaction(
                ticker=row_ticker or ticker,
                filing_date=_parse_date(filing_raw),
                date=_parse_date(trade_raw),
                insider_name=insider_name,
                role=role,
                transaction_type=_normalize_trade_type(trade_type_raw),
                shares=_parse_signed_int(qty_raw),
                price=_parse_money(price_raw),
                value_usd=_parse_money(value_raw),
            )
        except (ValueError, KeyError) as exc:
            self.logger.warning(
                "openinsider_row_parse_failed",
                ticker=ticker,
                error=str(exc)[:200],
            )
            return None


# ===== Pure helpers =====


def _parse_date(raw: str) -> date:
    """Parse 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS' → `date`."""
    head = raw.split(" ", 1)[0]
    return datetime.strptime(head, "%Y-%m-%d").date()


def _parse_money(raw: str) -> float:
    """Parse '+$1,234,567' / '-$369,460' / '$290.00' / '' → float."""
    cleaned = raw.replace("$", "").replace(",", "").replace(" ", "")
    if not cleaned or cleaned in ("+", "-"):
        return 0.0
    return float(cleaned)


def _parse_signed_int(raw: str) -> int:
    """Parse '+57' / '-1,274' / '38,713' / '' → int. Drops commas, keeps sign."""
    cleaned = raw.replace(",", "").replace(" ", "")
    if not cleaned or cleaned in ("+", "-"):
        return 0
    return int(cleaned)


def _normalize_trade_type(raw: str) -> str:
    """'S - Sale+OE' → 'S-OE', 'P - Purchase' → 'P'.

    Unknown descriptions fall back to the leading single-letter code (or the
    raw string if even that is missing — preserves info for debugging).
    """
    if not raw:
        return ""
    parts = raw.split(" - ", 1)
    code = parts[0].strip()
    if len(parts) == 2:
        description = parts[1].strip()
        mapped = _TRADE_TYPE_DESCRIPTION_TO_CODE.get(description)
        if mapped is not None:
            return mapped
    return code or raw.strip()
