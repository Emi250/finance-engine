"""FMP (Financial Modeling Prep) data source — earnings calendar & estimates.

Scaffold introduced in Sprint 7 for the backtest PIT layer
(`src/backtest/pit_sources.py::FmpEarningsPIT`). The real HTTP
implementation is gated until Phase 11 when we run the first historical
baseline — at that point this source will host:

- `fetch_earning_calendar(ticker, start, end)` — historical actuals
  (immutable post-report), feeds the `earnings_momentum.surprise` signal.
- `fetch_analyst_estimates(...)` — for the analyst-filtered pillar
  once we have analyst-id-level data (see CLAUDE.md mistakes journal).

FMP endpoint reference: https://site.financialmodelingprep.com/developer/docs
"""

from __future__ import annotations

from datetime import date
from typing import Any

from src.config import settings
from src.sources.base import AbstractSource, SourceConfig


class FmpSource(AbstractSource):
    """Async FMP client. Historical earnings calendar for backtest PIT mode."""

    BASE_URL = "https://financialmodelingprep.com/api/"
    EARNINGS_ENDPOINT = "v3/historical/earning_calendar/{symbol}"

    def __init__(self, api_key: str | None = None) -> None:
        config = SourceConfig(
            name="fmp",
            base_url=self.BASE_URL,
            # Historical earnings are immutable — cache aggressively.
            default_cache_ttl_seconds=24 * 60 * 60,
            rate_limit_per_second=4.0,
            timeout_seconds=30.0,
        )
        super().__init__(config)
        self._api_key = api_key or settings.fmp_api_key.get_secret_value()

    async def fetch_earning_calendar(
        self,
        ticker: str,
        *,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """PIT-mode historical earnings calendar fetch.

        Calls FMP `v3/historical/earning_calendar/{symbol}` and filters to
        `reportedDate in [start, end]`. Returns dicts shaped like
        `{reportedDate, epsActual, epsEstimated, revenueActual,
        revenueEstimated, surpriseActual}`. `surpriseActual` is
        `(actual - estimated) / |estimated|` when both are present, else
        `None`.

        Earnings rows are immutable once the company reports, so we cache
        24h. The `FmpEarningsPIT` wrapper additionally clips to
        `<= horizon.cutoff`.
        """
        if not self._api_key:
            raise ValueError(
                "FMP_API_KEY not configured — historical earnings calendar requires "
                "a paid FMP tier; set the env var or pass api_key explicitly"
            )

        params = {
            "apikey": self._api_key,
            "from": start.isoformat(),
            "to": end.isoformat(),
        }
        endpoint = self.EARNINGS_ENDPOINT.format(symbol=ticker.upper())
        async with self.client() as client:
            raw = await self.fetch_json(client, endpoint, params=params)

        return [
            normalized
            for normalized in (_normalize_earnings_row(row, start, end) for row in raw or [])
            if normalized is not None
        ]


def _normalize_earnings_row(row: dict[str, Any], start: date, end: date) -> dict[str, Any] | None:
    raw_date = row.get("date")
    if not isinstance(raw_date, str):
        return None
    try:
        reported = date.fromisoformat(raw_date[:10])
    except ValueError:
        return None
    if not (start <= reported <= end):
        return None

    eps_actual = _as_float(row.get("eps"))
    eps_est = _as_float(row.get("epsEstimated"))
    surprise: float | None = None
    if eps_actual is not None and eps_est is not None and eps_est != 0:
        surprise = (eps_actual - eps_est) / abs(eps_est)

    return {
        "reportedDate": reported,
        "epsActual": eps_actual,
        "epsEstimated": eps_est,
        "revenueActual": _as_float(row.get("revenue")),
        "revenueEstimated": _as_float(row.get("revenueEstimated")),
        "surpriseActual": surprise,
    }


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


__all__ = ["FmpSource"]
