"""CBOE data source — daily equity put/call ratio.

Scaffold introduced in Sprint 7 for the backtest PIT layer
(`src/backtest/pit_sources.py::CboePIT`). The real CSV-download
implementation is gated until Phase 11 when we run the first historical
baseline.

The put/call ratio feeds the Layer 2 `sentiment_contrarian` pillar:
extreme high P/C = extreme fear = contrarian-bullish; extreme low P/C =
extreme greed = contrarian-bearish.

CBOE publishes a daily CSV (`equity_pc.csv` style endpoint under
`cdn.cboe.com/api/global/...`); the file is small and immutable per day,
so we cache 24h.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from datetime import date
from io import StringIO
from typing import Any

from src.sources.base import AbstractSource, SourceConfig


class CboeSource(AbstractSource):
    """Async CBOE client for the daily equity put/call ratio CSV."""

    BASE_URL = "https://cdn.cboe.com/"
    # CBOE publishes the equity-only P/C ratio time series as a small CSV at
    # the URL below. The file is appended once a day; the historical archive
    # spans 2019+. If CBOE re-organises the path we override via the constant.
    CSV_ENDPOINT = "api/global/us_indices/daily_prices/EQUITY_pc.csv"

    # CSV header variants seen in the wild — we try them in order.
    _DATE_COLUMNS: tuple[str, ...] = ("DATE", "Date", "date")
    _RATIO_COLUMNS: tuple[str, ...] = ("RATIO", "P/C Ratio", "PCRatio", "ratio")

    def __init__(self) -> None:
        config = SourceConfig(
            name="cboe",
            base_url=self.BASE_URL,
            default_cache_ttl_seconds=24 * 60 * 60,
            rate_limit_per_second=1.0,
            timeout_seconds=30.0,
        )
        super().__init__(config)

    async def fetch_putcall_daily(
        self,
        *,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """PIT-mode daily equity put/call ratio fetch.

        Downloads the CBOE daily P/C CSV (one HTTP GET, cached 24h since
        the file is append-only) and filters rows to `date in [start, end]`.
        Returns dicts shaped like `{date, ratio}` ordered oldest-first.
        The `CboePIT` wrapper additionally clips to `<= horizon.cutoff`.
        """
        text = await self._fetch_putcall_csv_text()
        rows = _parse_putcall_csv(
            text,
            date_columns=self._DATE_COLUMNS,
            ratio_columns=self._RATIO_COLUMNS,
        )
        rows = [r for r in rows if start <= r["date"] <= end]
        rows.sort(key=lambda r: r["date"])
        return rows

    async def _fetch_putcall_csv_text(self) -> str:
        key = self._cache_key("putcall_daily", None)
        cached = self.cache_get(key)
        if cached is not None:
            self.logger.debug("source_cache_hit", endpoint=self.CSV_ENDPOINT)
            return str(cached)

        await self._limiter.acquire()
        async with self.client() as client:

            async def _op() -> str:
                self.logger.info("source_fetch_start", endpoint=self.CSV_ENDPOINT)
                response = await client.get(self.CSV_ENDPOINT)
                response.raise_for_status()
                self.logger.info(
                    "source_fetch_ok",
                    endpoint=self.CSV_ENDPOINT,
                    status=response.status_code,
                )
                return response.text

            text = await self.run_with_retry(_op, op_name=f"GET {self.CSV_ENDPOINT}")

        self.cache_set(key, text)
        return text


def _parse_putcall_csv(
    text: str,
    *,
    date_columns: tuple[str, ...],
    ratio_columns: tuple[str, ...],
) -> list[dict[str, Any]]:
    reader = csv.DictReader(StringIO(text))
    if reader.fieldnames is None:
        return []
    date_col = _first_present(reader.fieldnames, date_columns)
    ratio_col = _first_present(reader.fieldnames, ratio_columns)
    if date_col is None or ratio_col is None:
        return []

    out: list[dict[str, Any]] = []
    for row in reader:
        parsed_date = _safe_iso_date(row.get(date_col))
        ratio = _as_float(row.get(ratio_col))
        if parsed_date is None or ratio is None:
            continue
        out.append({"date": parsed_date, "ratio": ratio})
    return out


def _first_present(headers: Sequence[str], candidates: tuple[str, ...]) -> str | None:
    header_set = {h.strip() for h in headers}
    for c in candidates:
        if c in header_set:
            return c
    return None


def _safe_iso_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        return date.fromisoformat(cleaned[:10])
    except ValueError:
        pass
    # CBOE sometimes ships MM/DD/YYYY — handle that defensively.
    parts = cleaned.split("/")
    if len(parts) == 3:
        try:
            month, day, year = (int(p) for p in parts)
            return date(year, month, day)
        except ValueError:
            return None
    return None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


__all__ = ["CboeSource"]
