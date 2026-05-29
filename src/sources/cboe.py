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

from datetime import date
from typing import Any

from src.sources.base import AbstractSource, SourceConfig


class CboeSource(AbstractSource):
    """Async CBOE client. Stub until the PIT baseline run (Phase 11)."""

    BASE_URL = "https://cdn.cboe.com/"

    def __init__(self) -> None:
        config = SourceConfig(
            name="cboe",
            base_url=self.BASE_URL,
            default_cache_ttl_seconds=24 * 60 * 60,
            rate_limit_per_second=1.0,
            timeout_seconds=30.0,
        )
        super().__init__(config)

    # TODO(sprint7): real HTTP/parsing impl before baseline run
    async def fetch_putcall_daily(
        self,
        *,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """PIT-mode daily equity put/call ratio fetch.

        Downloads the CBOE daily P/C CSV and filters rows to
        `date in [start, end]`. Returns dicts shaped like
        `{date, ratio}` ordered oldest-first. The `CboePIT` wrapper
        additionally clips to `<= horizon.cutoff`.
        """
        raise NotImplementedError("PIT-mode source method — implement before Phase 11 baseline run")


__all__ = ["CboeSource"]
