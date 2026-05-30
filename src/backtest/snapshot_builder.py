"""Snapshot builder — Pass 1 of the backtest pipeline.

For each (ticker, as_of_date) in the grid, ask the PIT wrappers for
the data each layer needs and assemble a `DecisionInput`-shaped dict
that Pass 2 will feed back through `compute_decision()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID

import structlog

from src.backtest.models import (
    BacktestCadence,
    BacktestSnapshotPayload,
    DataQualityStatus,
)
from src.backtest.pit_sources import (
    CboePIT,
    FmpEarningsPIT,
    FredPIT,
    GoogleTrendsPIT,
    PITHorizon,
    SecEdgarPIT,
    YFinancePIT,
)
from src.config import settings

logger = structlog.get_logger(__name__)


def generate_grid_dates(
    date_from: date,
    date_to: date,
    cadence: BacktestCadence,
) -> list[date]:
    """Generate the list of as-of dates that drive the backtest grid.

    - WEEKLY → aligns to Monday (weekday() == 0). If `date_from` is itself
      a Monday it is included; otherwise the first Monday on or after
      `date_from` is the starting point.
    - MONTHLY → first calendar day of every month within the range.
    """
    if cadence is BacktestCadence.WEEKLY:
        offset = (7 - date_from.weekday()) % 7  # 0 if already Monday
        first = date_from + timedelta(days=offset)
        out: list[date] = []
        cur = first
        while cur <= date_to:
            out.append(cur)
            cur = cur + timedelta(days=7)
        return out

    # monthly: first calendar day of each month inside [date_from, date_to]
    out_m: list[date] = []
    year, month = date_from.year, date_from.month
    while date(year, month, 1) <= date_to:
        d = date(year, month, 1)
        if d >= date_from:
            out_m.append(d)
        month += 1
        if month > 12:
            month = 1
            year += 1
    return out_m


@dataclass(frozen=True)
class PITBundle:
    """All PIT wrappers needed to build a single snapshot.

    Created once per as-of date (the horizon is shared) and passed into
    `build_snapshot` for every ticker on that date.
    """

    horizon: PITHorizon
    fred: FredPIT
    yfin: YFinancePIT
    edgar: SecEdgarPIT
    fmp: FmpEarningsPIT
    cboe: CboePIT
    google_trends: GoogleTrendsPIT


ETF_TICKERS: set[str] = {t.upper() for t in settings.etf_list}


async def build_snapshot(
    run_id: UUID,
    ticker: str,
    bundle: PITBundle,
) -> BacktestSnapshotPayload:
    """Assemble one `BacktestSnapshotPayload` for `(ticker, bundle.horizon)`.

    ETFs (per `settings.etf_list`) skip the smart-money / earnings /
    valuation / sentiment pillars and go straight to macro + timing.
    """
    is_etf = ticker.upper() in ETF_TICKERS
    decision_input: dict[str, Any] = {"ticker": ticker, "etf_bypass": is_etf}
    quality: dict[str, DataQualityStatus] = {}

    # ----- Layer 1 macro (ticker-independent but per-snapshot for cache hits)
    for signal_name, series_id in bundle.fred.SIGNAL_TO_SERIES.items():
        obs = await bundle.fred.fetch_series_pit(series_id)
        decision_input[signal_name] = obs[-1]["value"] if obs else None
        quality[signal_name] = bundle.fred.status_for(signal_name)

    # ----- Layer 3 timing + entry price (always)
    ohlcv = await bundle.yfin.fetch_ohlcv_pit(ticker, lookback_days=400)
    decision_input["ohlcv"] = ohlcv.to_dicts() if not ohlcv.is_empty() else []
    quality["timing.ohlcv"] = bundle.yfin.status_for("timing.ohlcv")

    if not is_etf:
        # ----- Layer 2 smart_money (Form 4 + 13D/13G)
        form4 = await bundle.edgar.fetch_form4_pit(ticker, lookback_days=90)
        d13 = await bundle.edgar.fetch_13d_13g_pit(ticker, lookback_days=180)
        decision_input["smart_money.openinsider_cluster"] = form4
        decision_input["smart_money.13d_13g"] = d13
        quality["smart_money.openinsider_cluster"] = bundle.edgar.status_for(
            "smart_money.openinsider_cluster"
        )
        quality["smart_money.13d_13g"] = bundle.edgar.status_for("smart_money.13d_13g")
        # Production stubs stay stub (no PIT source yet).
        for stub in (
            "smart_money.13f_top_funds",
            "smart_money.congressional_buys",
            "analyst_filtered",
            "sentiment_contrarian.social_zscore",
        ):
            quality[stub] = DataQualityStatus.STUB
            decision_input[stub] = None

        # ----- Layer 2 earnings_momentum
        earnings = await bundle.fmp.fetch_earnings_pit(ticker, lookback_quarters=4)
        decision_input["earnings_momentum.surprise"] = earnings
        quality["earnings_momentum.surprise"] = bundle.fmp.status_for("earnings_momentum.surprise")
        quality["earnings_momentum.eps_revisions"] = DataQualityStatus.STUB
        decision_input["earnings_momentum.eps_revisions"] = None

        # ----- Layer 2 valuation (partial: fwd P/E stays stub until FMP wired up)
        quality["valuation.fwd_pe"] = DataQualityStatus.STUB
        decision_input["valuation.fwd_pe"] = None

        # ----- Layer 2 sentiment_contrarian
        pc = await bundle.cboe.fetch_putcall_pit(lookback_days=30)
        gt = await bundle.google_trends.fetch_interest_pit(keyword=ticker, lookback_days=90)
        decision_input["sentiment_contrarian.put_call_ratio"] = pc
        decision_input["sentiment_contrarian.google_trends"] = gt
        quality["sentiment_contrarian.put_call_ratio"] = bundle.cboe.status_for(
            "sentiment_contrarian.put_call_ratio"
        )
        quality["sentiment_contrarian.google_trends"] = bundle.google_trends.status_for(
            "sentiment_contrarian.google_trends"
        )

    return BacktestSnapshotPayload(
        run_id=run_id,
        ticker=ticker,
        as_of_date=bundle.horizon.as_of_date,
        decision_input=decision_input,
        data_quality=quality,
        built_at=datetime.now(UTC),
    )
