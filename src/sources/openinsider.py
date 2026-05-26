"""OpenInsider data source — Form 4 insider transaction scraping.

**Status**: stub. Real scraping lands in SPEC §15 sprint 3 ("Pilar smart_money —
OpenInsider + WhaleWisdom scraping"). For now, `fetch_recent_transactions`
returns an empty list and logs a `pending=True` event so the smart_money
endpoint can wire end-to-end against this seam without blocking on the scraper.

When the real scraper lands, only `fetch_recent_transactions` needs to grow a
body that hits http://openinsider.com/screener?s=<ticker>&...; the
`InsiderTransaction` schema (defined in `src/scoring/layer2_selection.py`) and
the consumer signature stay stable.
"""

from __future__ import annotations

import structlog

from src.scoring.layer2_selection import InsiderTransaction
from src.sources.base import AbstractSource, SourceConfig

logger = structlog.get_logger(__name__)


class OpenInsiderSource(AbstractSource):
    """Async OpenInsider client (stub — see module docstring)."""

    BASE_URL = "http://openinsider.com/"

    def __init__(self) -> None:
        config = SourceConfig(
            name="openinsider",
            base_url=self.BASE_URL,
            default_cache_ttl_seconds=12 * 60 * 60,  # 12h — insider data updates daily
            rate_limit_per_second=1.0,  # be a polite scraper
            timeout_seconds=30.0,
        )
        super().__init__(config)

    async def fetch_recent_transactions(
        self,
        ticker: str,
        lookback_days: int = 90,
    ) -> list[InsiderTransaction]:
        """Return all insider transactions for `ticker` in the last `lookback_days`.

        Stub implementation — always returns `[]`. Logs at info level so the
        gap is observable in production logs.
        """
        logger.info(
            "openinsider_stub_called",
            ticker=ticker,
            lookback_days=lookback_days,
            pending=True,
        )
        return []


__all__ = ["OpenInsiderSource"]
