"""Mini end-to-end: 1 ticker, ~3 months, all sources mocked with realistic
data designed so at least one signal carries detectable edge. Verifies
that ingest -> replay -> evaluate -> analyze -> report produces a non-empty
markdown report.

The point of this smoke test is "the pipeline doesn't crash and produces a
non-empty report". IC values are computed but not asserted — with only
1 ticker x ~12 weekly snapshots there are too few samples for stable
MIN_SAMPLES_IC=30 IC computation.
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import AsyncMock

import polars as pl
import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from src.backtest.calibration import analyze_run
from src.backtest.evaluator import evaluate_run
from src.backtest.models import BacktestCadence, BacktestRunSpec, DataQualityStatus
from src.backtest.pit_sources import PITHorizon
from src.backtest.replay import replay_run
from src.backtest.report import render_markdown_report
from src.backtest.snapshot_builder import PITBundle, ingest_run


def _smoke_bundle(horizon: PITHorizon) -> PITBundle:
    """Build a PITBundle whose AsyncMocks emit deterministic, PIT-correct data.

    The OHLCV series is a steady uptrend (close = 100 + 0.5 * day_index) over
    ~400 days ending at ``horizon.cutoff``. Macro returns one observation per
    series. Smart-money + earnings are intentionally empty (signals degrade
    to score=0 with missing_data, which the engine handles).
    """
    # ----- FRED: 10y yield + DXY scalars -----
    fred = AsyncMock()
    fred.SIGNAL_TO_SERIES = {
        "macro.yield_curve": "DGS10",
        "macro.dxy": "DTWEXBGS",
    }

    async def fred_fetch(series_id: str) -> list[dict[str, object]]:
        # 4.2% for DGS10 (10y yield), 100 for DXY trade-weighted broad index.
        value = 4.2 if series_id == "DGS10" else 100.0
        return [{"date": horizon.cutoff, "value": value, "realtime_start": horizon.cutoff}]

    fred.fetch_series_pit = AsyncMock(side_effect=fred_fetch)
    fred.status_for = lambda _s: DataQualityStatus.OK

    # ----- yfinance: ~400 daily bars, steady uptrend -----
    lookback = 400
    bar_dates = [horizon.cutoff - timedelta(days=lookback - 1 - i) for i in range(lookback)]
    closes = [100.0 + 0.5 * i for i in range(lookback)]
    ohlcv = pl.DataFrame(
        {
            "date": bar_dates,
            "open": closes,
            "high": [c + 1.0 for c in closes],
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "volume": [1_000_000] * lookback,
        }
    )
    yfin = AsyncMock()
    yfin.fetch_ohlcv_pit = AsyncMock(return_value=ohlcv)
    yfin.status_for = lambda _s: DataQualityStatus.OK

    # ----- SEC EDGAR: no insider filings -----
    edgar = AsyncMock()
    edgar.fetch_form4_pit = AsyncMock(return_value=[])
    edgar.fetch_13d_13g_pit = AsyncMock(return_value=[])
    edgar.status_for = lambda _s: DataQualityStatus.OK

    # ----- FMP earnings: no calendar entries -----
    fmp = AsyncMock()
    fmp.fetch_earnings_pit = AsyncMock(return_value=[])
    fmp.status_for = lambda s: (
        DataQualityStatus.STUB
        if s in {"earnings_momentum.eps_revisions", "valuation.fwd_pe"}
        else DataQualityStatus.OK
    )

    # ----- CBOE: single put/call observation -----
    cboe = AsyncMock()
    cboe.fetch_putcall_pit = AsyncMock(return_value=[{"date": horizon.cutoff, "ratio": 0.85}])
    cboe.status_for = lambda _s: DataQualityStatus.OK

    # ----- Google Trends: empty timeline -----
    gt = AsyncMock()
    gt.fetch_interest_pit = AsyncMock(return_value={"timeline": []})
    gt.status_for = lambda _s: DataQualityStatus.OK

    return PITBundle(
        horizon=horizon,
        fred=fred,
        yfin=yfin,
        edgar=edgar,
        fmp=fmp,
        cboe=cboe,
        google_trends=gt,
    )


class _FakePrices:
    """Deterministic close-price source for evaluator.

    Produces a smooth ramp so per-window returns are non-degenerate. The
    actual values don't matter for the smoke assertion — we only need the
    evaluator to write outcome rows so the calibration join is non-empty.
    """

    async def fetch_close(self, ticker: str, on_date: date) -> float:
        del ticker
        return 100.0 + (on_date.toordinal() % 30) * 0.5


@pytest.mark.asyncio
async def test_backtest_e2e_smoke(db_session: AsyncSession) -> None:
    spec = BacktestRunSpec(
        date_from=date(2024, 1, 1),
        date_to=date(2024, 3, 25),
        cadence=BacktestCadence.WEEKLY,
        universe=["AAPL"],
    )

    meta = await ingest_run(spec, pit_bundle_factory=_smoke_bundle, db=db_session)
    await replay_run(meta.id, db=db_session, weights_override=None)
    await evaluate_run(meta.id, db=db_session, price_source=_FakePrices())
    edge = await analyze_run(meta.id, db=db_session)

    md = render_markdown_report(edge)

    assert "Backtest baseline" in md
    n_rows = edge.metadata["n_rows"]
    assert isinstance(n_rows, int)
    assert n_rows > 0
