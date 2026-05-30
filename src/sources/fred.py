"""FRED data source — Federal Reserve Economic Data API.

Per SPEC.md §5, FRED owns **3 of the 6** Layer 1 macro signals. The other 3
live in different sources that haven't been built yet — `LAYER1_SOURCES_MAP`
below records the full mapping so missing-source bugs surface as KeyErrors
rather than silent zeros.

| Layer 1 signal       | Source     | Series / Ticker | Status |
|----------------------|------------|-----------------|--------|
| yield_curve_2s10s    | FRED       | T10Y2Y          | ✅ here |
| hy_spreads           | FRED       | BAMLH0A0HYM2    | ✅ here |
| nfci                 | FRED       | NFCI            | ✅ here |
| ism_pmi              | FMP / ISM  | (manual)        | TODO src/sources/fmp.py |
| vix                  | yfinance   | ^VIX            | TODO src/sources/yfinance_src.py |
| dxy_trend            | yfinance   | DX-Y.NYB        | TODO src/sources/yfinance_src.py |

FRED API reference: https://fred.stlouisfed.org/docs/api/fred/
"""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from src.config import settings
from src.sources.base import AbstractSource, SourceConfig

# Full Layer 1 mapping per SPEC §5 — keep both halves visible here.
LAYER1_SOURCES_MAP: dict[str, tuple[Literal["fred", "yfinance", "fmp"], str]] = {
    "yield_curve_2s10s": ("fred", "T10Y2Y"),
    "hy_spreads": ("fred", "BAMLH0A0HYM2"),
    "nfci": ("fred", "NFCI"),
    "ism_pmi": ("fmp", "ISM"),
    "vix": ("yfinance", "^VIX"),
    "dxy_trend": ("yfinance", "DX-Y.NYB"),
}

FRED_SERIES_FOR_LAYER1: dict[str, str] = {
    signal: series for signal, (src, series) in LAYER1_SOURCES_MAP.items() if src == "fred"
}


# ===== Models =====


class FredObservation(BaseModel):
    """A single FRED observation. Value is None when FRED returns '.' (missing)."""

    date: date
    value: float | None


class FredSeries(BaseModel):
    """A full FRED series with parsed observations sorted ascending by date."""

    series_id: str
    observations: list[FredObservation]

    @property
    def latest(self) -> FredObservation | None:
        for obs in reversed(self.observations):
            if obs.value is not None:
                return obs
        return None

    @property
    def latest_value(self) -> float | None:
        latest = self.latest
        return latest.value if latest is not None else None


# ===== Source =====


class FredSource(AbstractSource):
    """Async FRED client. Reads `FRED_API_KEY` from settings unless passed explicitly."""

    BASE_URL = "https://api.stlouisfed.org/fred/"
    ENDPOINT = "series/observations"

    def __init__(self, api_key: str | None = None) -> None:
        config = SourceConfig(
            name="fred",
            base_url=self.BASE_URL,
            default_cache_ttl_seconds=4 * 60 * 60,  # 4h per SPEC §10
            rate_limit_per_second=2.0,  # FRED allows ~120 req/min
            timeout_seconds=30.0,
            retry_attempts=3,
            retry_min_wait=2.0,
            retry_max_wait=10.0,
        )
        super().__init__(config)
        self._api_key = api_key or settings.fred_api_key.get_secret_value()
        if not self._api_key:
            raise ValueError(
                "FRED_API_KEY not configured — set the env var or pass api_key explicitly"
            )

    async def fetch_series(
        self,
        client: httpx.AsyncClient,
        series_id: str,
        observation_start: date | None = None,
        observation_end: date | None = None,
        *,
        cache: bool = True,
    ) -> FredSeries:
        """Fetch any FRED series by ID."""
        params: dict[str, Any] = {
            "series_id": series_id,
            "api_key": self._api_key,
            "file_type": "json",
            "sort_order": "asc",
        }
        if observation_start is not None:
            params["observation_start"] = observation_start.isoformat()
        if observation_end is not None:
            params["observation_end"] = observation_end.isoformat()

        raw = await self.fetch_json(client, self.ENDPOINT, params=params, cache=cache)
        return self._parse(series_id, raw)

    @staticmethod
    def _parse(series_id: str, raw: dict[str, Any]) -> FredSeries:
        observations: list[FredObservation] = []
        for row in raw.get("observations", []):
            raw_val = row.get("value", ".")
            value = None if raw_val in (".", "", None) else float(raw_val)
            observations.append(FredObservation(date=date.fromisoformat(row["date"]), value=value))
        return FredSeries(series_id=series_id, observations=observations)

    # ===== Convenience: the 3 SPEC §5 Layer 1 signals owned by FRED =====

    async def fetch_yield_curve_2s10s(
        self,
        client: httpx.AsyncClient,
        observation_start: date | None = None,
        *,
        cache: bool = True,
    ) -> FredSeries:
        """10Y - 2Y Treasury spread (basis points). Inversion → recession signal."""
        return await self.fetch_series(
            client, "T10Y2Y", observation_start=observation_start, cache=cache
        )

    async def fetch_hy_spreads(
        self,
        client: httpx.AsyncClient,
        observation_start: date | None = None,
        *,
        cache: bool = True,
    ) -> FredSeries:
        """ICE BofA US High Yield Index Option-Adjusted Spread (basis points)."""
        return await self.fetch_series(
            client, "BAMLH0A0HYM2", observation_start=observation_start, cache=cache
        )

    async def fetch_nfci(
        self,
        client: httpx.AsyncClient,
        observation_start: date | None = None,
        *,
        cache: bool = True,
    ) -> FredSeries:
        """Chicago Fed National Financial Conditions Index."""
        return await self.fetch_series(
            client, "NFCI", observation_start=observation_start, cache=cache
        )

    async def fetch_dgs10(
        self,
        client: httpx.AsyncClient,
        observation_start: date | None = None,
        *,
        cache: bool = True,
    ) -> FredSeries:
        """10-Year Treasury Constant Maturity Rate (`DGS10`, percent).

        Used by the Layer 2 `valuation` pillar (SPEC §6) as the
        risk-free benchmark for FCF yield comparisons. FRED publishes
        DGS10 daily; the latest non-null value is the spot 10y yield in
        percent (e.g. 4.32 = 4.32%).
        """
        return await self.fetch_series(
            client, "DGS10", observation_start=observation_start, cache=cache
        )

    async def fetch_dgs10_latest(self, *, cache: bool = True) -> float | None:
        """Convenience: latest 10y yield (percent) as a single float.

        Owns the `httpx.AsyncClient` lifecycle so the Layer 2 aggregator
        can pull it without managing the client. Returns `None` if FRED
        has no recent observations (extremely unlikely for DGS10, but
        defended for unit-test mockability).
        """
        async with self.client() as client:
            series = await self.fetch_dgs10(client, cache=cache)
        return series.latest_value

    async def fetch_observations_alfred(
        self,
        *,
        series_id: str,
        realtime_end: date,
    ) -> list[dict[str, Any]]:
        """PIT-mode FRED ALFRED observation fetch.

        ALFRED (https://alfred.stlouisfed.org/) is FRED's archival service:
        each observation carries a `realtime_start` / `realtime_end` so we
        can query the series *as it was known on* a historical date — no
        revision look-ahead. The PIT wrapper (`FredPIT`) calls this and
        clips defensively to `realtime_start <= horizon.cutoff`.

        Server-side we ask FRED for every vintage published on or before
        `realtime_end` by passing `realtime_start=1776-07-04` (FRED's
        documented minimum realtime period). The response is one row per
        `(observation_date, vintage_window)` tuple. Rows are returned
        sorted by `realtime_start` ascending — the publication timeline.

        Returns a list of `{date, value, realtime_start, realtime_end}`
        dicts. `value` is `None` when FRED returns `"."` (missing).
        """
        params: dict[str, Any] = {
            "series_id": series_id,
            "api_key": self._api_key,
            "file_type": "json",
            "sort_order": "asc",
            "realtime_start": "1776-07-04",
            "realtime_end": realtime_end.isoformat(),
        }
        async with self.client() as client:
            raw = await self.fetch_json(client, self.ENDPOINT, params=params, cache=True)
        return self._parse_alfred(raw)

    @staticmethod
    def _parse_alfred(raw: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for row in raw.get("observations", []):
            raw_val = row.get("value", ".")
            value = None if raw_val in (".", "", None) else float(raw_val)
            out.append(
                {
                    "date": date.fromisoformat(row["date"]),
                    "value": value,
                    "realtime_start": date.fromisoformat(row["realtime_start"]),
                    "realtime_end": date.fromisoformat(row["realtime_end"]),
                }
            )
        return out

    async def fetch_all_fred_layer1(
        self,
        client: httpx.AsyncClient,
        observation_start: date | None = None,
        *,
        cache: bool = True,
    ) -> dict[str, FredSeries]:
        """Fetch all FRED-owned Layer 1 signals in parallel.

        Returns a dict keyed by SPEC signal name. Does NOT include ism_pmi /
        vix / dxy_trend — those belong to other sources (see `LAYER1_SOURCES_MAP`).
        """
        results = await asyncio.gather(
            self.fetch_yield_curve_2s10s(client, observation_start, cache=cache),
            self.fetch_hy_spreads(client, observation_start, cache=cache),
            self.fetch_nfci(client, observation_start, cache=cache),
        )
        return dict(zip(FRED_SERIES_FOR_LAYER1.keys(), results, strict=True))
