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

from src.sources.base import AbstractSource, SourceConfig


class FmpSource(AbstractSource):
    """Async FMP client. Stub until the PIT baseline run (Phase 11)."""

    BASE_URL = "https://financialmodelingprep.com/api/"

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
        self._api_key = api_key

    # TODO(sprint7): real HTTP/parsing impl before baseline run
    async def fetch_earning_calendar(
        self,
        ticker: str,
        *,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """PIT-mode historical earnings calendar fetch.

        Calls FMP `historical/earning_calendar/{symbol}` and filters to
        `reportedDate in [start, end]`. Returns dicts shaped like
        `{reportedDate, epsActual, epsEstimated, revenueActual,
        revenueEstimated, surpriseActual, ...}`.

        Earnings rows are immutable once the company reports, so we can
        cache 24h+ without PIT contamination. The `FmpEarningsPIT`
        wrapper additionally clips to `<= horizon.cutoff`.
        """
        raise NotImplementedError("PIT-mode source method — implement before Phase 11 baseline run")


__all__ = ["FmpSource"]
