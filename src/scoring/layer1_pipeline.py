"""Layer 1 pipeline — fetches raw macro inputs and produces a `LayerScore`.

Glues `src/sources/` (FRED + yfinance) to `compute_layer1` in
`src/scoring/layer1_macro.py`. Lives in `src/scoring/` because it's the Layer 1
entry point that both the API (`GET /macro/current`) and the scheduled job
(SPEC §15 sprint 2) share.

Unit conversions handled here (per SPEC §5 / `layer1_macro` thresholds):
- FRED T10Y2Y    : returned in pct → ×100 for basis points
- FRED HY OAS    : returned in pct → ×100 for basis points
- FRED NFCI      : unitless index, passed through
- yfinance ^VIX  : latest close, points
- yfinance DXY   : `(close / sma200 - 1) * 100`, pct vs SMA200
- ism_pmi        : manual monthly entry via `settings.ism_pmi_manual`
                   (ISM_PMI_MANUAL env). Not on FRED/FMP. When unset → None
                   and `compute_layer1` re-normalizes the surviving signals.

`fetch_layer1_raw_values` is what the route / job calls. It runs FRED + yfinance
in parallel via `asyncio.gather`. Per-source failures degrade gracefully: the
missing signal becomes `None` and `compute_layer1` re-normalizes the rest.
"""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import structlog

from src.config import settings
from src.scoring.base import LayerScore
from src.scoring.layer1_macro import compute_layer1
from src.sources.fred import FredSeries, FredSource
from src.sources.yfinance_src import PriceHistory, YFinanceSource

if TYPE_CHECKING:
    from src.backtest.weights_config import WeightsConfig

logger = structlog.get_logger(__name__)


# ===== Per-signal extractors =====


def _fred_pct_to_bp(series: FredSeries) -> float | None:
    """FRED returns rates in pct points; SPEC §5 thresholds expect basis points."""
    v = series.latest_value
    return None if v is None else v * 100.0


def _fred_index(series: FredSeries) -> float | None:
    return series.latest_value


def _vix_value(history: PriceHistory) -> float | None:
    return history.latest_close


def _dxy_trend(history: PriceHistory) -> float | None:
    """% deviation of latest close from SMA200 (needs ≥200 valid daily closes)."""
    closes = [p.close for p in history.points if not math.isnan(p.close)]
    if len(closes) < 200:
        logger.warning("dxy_trend_insufficient_history", n=len(closes))
        return None
    sma200 = sum(closes[-200:]) / 200.0
    if sma200 == 0:
        return None
    return (closes[-1] / sma200 - 1.0) * 100.0


# ===== Fetch + score =====


async def fetch_layer1_raw_values(
    fred: FredSource,
    yfin: YFinanceSource,
) -> dict[str, float | None]:
    """Fetch all available Layer 1 inputs in parallel.

    Returns a dict keyed by SPEC §5 signal name. Missing/failing signals are
    `None` so `compute_layer1` can re-normalize the surviving weights.
    """
    async with fred.client() as fred_client:
        results = await asyncio.gather(
            fred.fetch_yield_curve_2s10s(fred_client),
            fred.fetch_hy_spreads(fred_client),
            fred.fetch_nfci(fred_client),
            yfin.fetch_vix(),
            yfin.fetch_dxy(),
            return_exceptions=True,
        )

    t10y2y, hy, nfci, vix, dxy = (cast(Any, r) for r in results)

    raw: dict[str, float | None] = {
        "yield_curve_2s10s": _fred_pct_to_bp(t10y2y) if isinstance(t10y2y, FredSeries) else None,
        "hy_spreads": _fred_pct_to_bp(hy) if isinstance(hy, FredSeries) else None,
        "nfci": _fred_index(nfci) if isinstance(nfci, FredSeries) else None,
        "vix": _vix_value(vix) if isinstance(vix, PriceHistory) else None,
        "dxy_trend": _dxy_trend(dxy) if isinstance(dxy, PriceHistory) else None,
        # ism_pmi: not on FRED (discontinued) nor FMP's current API, so it's a
        # manual monthly entry via ISM_PMI_MANUAL. When unset (None),
        # `compute_layer1` renormalizes the surviving signals.
        "ism_pmi": settings.ism_pmi_manual,
    }

    for name, res in zip(
        ("yield_curve_2s10s", "hy_spreads", "nfci", "vix", "dxy_trend"),
        (t10y2y, hy, nfci, vix, dxy),
        strict=True,
    ):
        if isinstance(res, BaseException):
            logger.error("layer1_source_failed", signal=name, error=str(res)[:200])

    return raw


async def run_layer1(
    fred: FredSource,
    yfin: YFinanceSource,
    weights_override: WeightsConfig | None = None,
) -> LayerScore:
    """End-to-end Layer 1: fetch inputs → compute weighted macro score.

    `weights_override`, when supplied with `layer1_signal_weights`, replaces
    the production Layer 1 per-signal weights for this call only.
    """
    raw_values = await fetch_layer1_raw_values(fred, yfin)
    return compute_layer1(
        raw_values,
        computed_at=datetime.now(UTC),
        weights_override=weights_override,
    )


__all__ = ["fetch_layer1_raw_values", "run_layer1"]
