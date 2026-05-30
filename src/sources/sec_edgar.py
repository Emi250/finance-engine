"""SEC EDGAR data source — Schedule 13D / 13G beneficial-ownership filings.

Feeds the `13d_13g_filings` signal of the Layer 2 `smart_money` pillar
(SPEC §6). The premise: a fresh SC 13D (activist) or SC 13G (passive >5%
holder) filed *about* a watchlist company is a smart-money accumulation
signal. We do not parse the filing body (which would reveal increases vs.
exits) — presence + form type is the MVP signal; amendments score milder.

Two cached endpoints, both on SEC's free, no-key API:

1. `company_tickers.json` — authoritative ticker → CIK map. Cached 24h.
   Avoids hardcoding CIKs (which drift / error silently).
2. `submissions/CIK{cik}.json` — a filer/subject's recent filings. SC 13D/13G
   are indexed under the *subject* company's CIK, so they appear here.

SEC mandates a descriptive `User-Agent` with contact info on every request
(see `settings.sec_edgar_user_agent`). Requests without it get 403s.

Reference: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field

from src.config import settings
from src.sources.base import AbstractSource, SourceConfig

# Beneficial-ownership forms we track. Originals signal a new >5% stake;
# "/A" amendments are adjustments to an existing one.
FORM_13D = "SC 13D"
FORM_13G = "SC 13G"
FORM_13D_A = "SC 13D/A"
FORM_13G_A = "SC 13G/A"
TRACKED_FORMS: frozenset[str] = frozenset({FORM_13D, FORM_13G, FORM_13D_A, FORM_13G_A})

DEFAULT_LOOKBACK_DAYS: int = 90


# ===== Models =====


class Sec13DFiling(BaseModel):
    """One SC 13D/13G (or amendment) filing indexed to the subject company."""

    form: str
    filing_date: date
    accession: str


class Sec13DResult(BaseModel):
    """Recent beneficial-ownership filings for one ticker within the lookback."""

    ticker: str
    cik: str | None = None
    filings: list[Sec13DFiling] = Field(default_factory=list)
    unmapped: bool = False  # ticker had no CIK in company_tickers.json

    @property
    def has_original_13d(self) -> bool:
        return any(f.form == FORM_13D for f in self.filings)

    @property
    def has_original_13g(self) -> bool:
        return any(f.form == FORM_13G for f in self.filings)

    @property
    def has_any(self) -> bool:
        return bool(self.filings)


# ===== Source =====


class SecEdgarSource(AbstractSource):
    """Async SEC EDGAR client for SC 13D/13G filings (no API key required)."""

    BASE_URL = "https://www.sec.gov/"
    DATA_URL = "https://data.sec.gov/"
    # company_tickers.json lives on www.sec.gov (NOT data.sec.gov, which only
    # serves submissions/*). Use an absolute URL so it overrides the data.sec.gov
    # base_url; the submissions endpoint stays relative to the base.
    TICKERS_ENDPOINT = "https://www.sec.gov/files/company_tickers.json"

    def __init__(self, user_agent: str | None = None) -> None:
        config = SourceConfig(
            name="sec_edgar",
            base_url=self.DATA_URL,
            default_cache_ttl_seconds=24 * 60 * 60,  # 24h per SPEC §10 (13F/filings)
            rate_limit_per_second=8.0,  # SEC fair-access guideline is <10 req/s
            timeout_seconds=30.0,
        )
        super().__init__(config)
        self._user_agent = user_agent or settings.sec_edgar_user_agent

    @asynccontextmanager
    async def client(self) -> AsyncIterator[httpx.AsyncClient]:
        """Override to attach the SEC-mandated User-Agent header."""
        async with httpx.AsyncClient(
            base_url=self.config.base_url or "",
            timeout=httpx.Timeout(self.config.timeout_seconds),
            headers={"User-Agent": self._user_agent, "Accept-Encoding": "gzip, deflate"},
        ) as c:
            yield c

    @staticmethod
    def _normalize_ticker(ticker: str) -> str:
        """SEC's company_tickers.json uses '-' for share classes (BRK-B, not BRK.B)."""
        return ticker.upper().replace(".", "-")

    async def fetch_cik_for_ticker(self, client: httpx.AsyncClient, ticker: str) -> str | None:
        """Resolve a ticker to its zero-padded 10-digit CIK, or None if unknown."""
        raw = await self.fetch_json(client, self.TICKERS_ENDPOINT)
        wanted = self._normalize_ticker(ticker)
        for entry in raw.values():
            sec_ticker = str(entry.get("ticker", "")).upper()
            if sec_ticker == wanted:
                return f"{int(entry['cik_str']):010d}"
        return None

    async def fetch_recent_13d_13g(
        self,
        ticker: str,
        *,
        lookback_days: int = DEFAULT_LOOKBACK_DAYS,
        as_of: datetime | None = None,
    ) -> Sec13DResult:
        """Return SC 13D/13G filings for `ticker` within the lookback window.

        Resolves the CIK first; an unmapped ticker yields `unmapped=True` and an
        empty filing list (the scorer treats that as a neutral, pending signal).
        """
        normalized = ticker.upper()
        cutoff = (as_of or datetime.now(UTC)).date()
        window_start = date.fromordinal(cutoff.toordinal() - lookback_days)

        async with self.client() as client:
            cik = await self.fetch_cik_for_ticker(client, normalized)
            if cik is None:
                self.logger.info("sec_edgar_ticker_unmapped", ticker=normalized)
                return Sec13DResult(ticker=normalized, unmapped=True)

            raw = await self.fetch_json(client, f"submissions/CIK{cik}.json")

        filings = self._parse_filings(raw, window_start, cutoff)
        self.logger.info(
            "sec_edgar_13d_13g_fetched",
            ticker=normalized,
            cik=cik,
            filings=len(filings),
        )
        return Sec13DResult(ticker=normalized, cik=cik, filings=filings)

    @staticmethod
    def _parse_filings(raw: dict[str, Any], window_start: date, cutoff: date) -> list[Sec13DFiling]:
        """Extract tracked 13D/13G forms within [window_start, cutoff].

        `filings.recent` is column-oriented: parallel arrays for `form`,
        `filingDate`, `accessionNumber`. We zip them and keep tracked forms.
        """
        recent = (raw.get("filings") or {}).get("recent") or {}
        forms = recent.get("form") or []
        dates = recent.get("filingDate") or []
        accessions = recent.get("accessionNumber") or []

        out: list[Sec13DFiling] = []
        for form, filing_date_str, accession in zip(forms, dates, accessions, strict=False):
            if form not in TRACKED_FORMS:
                continue
            try:
                filed = date.fromisoformat(filing_date_str)
            except (TypeError, ValueError):
                continue
            if window_start <= filed <= cutoff:
                out.append(Sec13DFiling(form=form, filing_date=filed, accession=accession))
        return out

    async def fetch_form4_filings(
        self,
        ticker: str,
        *,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """PIT-mode Form 4 (insider transaction) filings fetch.

        Resolves ticker→CIK, hits `submissions/CIK{cik}.json`, filters
        `form == "4"` and `acceptedDate in [start, end]`. Returns
        `{acceptedDate, form, accession, filingDate, primaryDocument}`
        dicts — submission-level metadata only. Parsing the Form 4 XML
        body for `transactionType` / `shares` is out of scope here; the
        replay-side rehydration owns that step when it becomes
        load-bearing. The `SecEdgarPIT` wrapper further clips defensively
        to `<= horizon.cutoff`.

        An unmapped ticker yields `[]` (the scorer treats it as a neutral,
        pending signal — same contract as `fetch_recent_13d_13g`).
        """
        return await self._fetch_filings_pit(ticker, target_forms={"4"}, start=start, end=end)

    async def fetch_13d_13g_filings(
        self,
        ticker: str,
        *,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """PIT-mode SC 13D/13G filings fetch with explicit date window.

        Production path `fetch_recent_13d_13g(ticker, lookback_days=...)`
        uses "now" as the cutoff. This PIT variant takes an explicit
        `[start, end]` window so the backtest snapshot builder can replay
        a historical date. Returns dicts shaped like
        `{acceptedDate, form, accession, filingDate, primaryDocument}`.
        """
        return await self._fetch_filings_pit(
            ticker, target_forms=set(TRACKED_FORMS), start=start, end=end
        )

    async def _fetch_filings_pit(
        self,
        ticker: str,
        *,
        target_forms: set[str],
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """Shared backbone for Form 4 / 13D/13G PIT fetches.

        SEC's submissions JSON exposes a `filings.recent` block as parallel
        column-oriented arrays. We use `acceptanceDateTime` (date portion)
        as the PIT anchor rather than `filingDate` because acceptance is
        when the filing actually becomes publicly visible. The wrapper
        still clips on `acceptedDate` defensively.
        """
        normalized = ticker.upper()
        async with self.client() as client:
            cik = await self.fetch_cik_for_ticker(client, normalized)
            if cik is None:
                self.logger.info("sec_edgar_pit_ticker_unmapped", ticker=normalized)
                return []
            raw = await self.fetch_json(client, f"submissions/CIK{cik}.json")

        return self._parse_filings_pit(raw, target_forms=target_forms, start=start, end=end)

    @staticmethod
    def _parse_filings_pit(
        raw: dict[str, Any],
        *,
        target_forms: set[str],
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        recent = (raw.get("filings") or {}).get("recent") or {}
        forms = recent.get("form") or []
        filing_dates = recent.get("filingDate") or []
        acceptances = recent.get("acceptanceDateTime") or []
        accessions = recent.get("accessionNumber") or []
        primary_docs = recent.get("primaryDocument") or []

        out: list[dict[str, Any]] = []
        for form, filing_date_str, accepted_str, accession, primary in zip(
            forms, filing_dates, acceptances, accessions, primary_docs, strict=False
        ):
            if form not in target_forms:
                continue
            accepted_date = _parse_acceptance_date(accepted_str) or _safe_iso_date(filing_date_str)
            if accepted_date is None or not (start <= accepted_date <= end):
                continue
            out.append(
                {
                    "acceptedDate": accepted_date,
                    "form": form,
                    "accession": accession,
                    "filingDate": _safe_iso_date(filing_date_str),
                    "primaryDocument": primary,
                }
            )
        return out


def _parse_acceptance_date(value: Any) -> date | None:
    """`acceptanceDateTime` arrives as `"YYYY-MM-DDTHH:MM:SS.sssZ"` — keep the date."""
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _safe_iso_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


__all__ = [
    "DEFAULT_LOOKBACK_DAYS",
    "FORM_13D",
    "FORM_13D_A",
    "FORM_13G",
    "FORM_13G_A",
    "TRACKED_FORMS",
    "Sec13DFiling",
    "Sec13DResult",
    "SecEdgarSource",
]
