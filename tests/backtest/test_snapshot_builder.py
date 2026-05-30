"""Tests for the snapshot builder (Pass 1)."""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock
from uuid import uuid4

import polars as pl
import pytest
from src.backtest.models import BacktestCadence, DataQualityStatus
from src.backtest.pit_sources import PITHorizon
from src.backtest.snapshot_builder import PITBundle, build_snapshot, generate_grid_dates


def test_weekly_grid_aligns_to_monday() -> None:
    dates = generate_grid_dates(
        date_from=date(2024, 1, 1),  # Monday
        date_to=date(2024, 1, 22),
        cadence=BacktestCadence.WEEKLY,
    )
    assert dates == [
        date(2024, 1, 1),
        date(2024, 1, 8),
        date(2024, 1, 15),
        date(2024, 1, 22),
    ]


def test_weekly_grid_skips_non_monday_start() -> None:
    dates = generate_grid_dates(
        date_from=date(2024, 1, 3),  # Wednesday
        date_to=date(2024, 1, 15),
        cadence=BacktestCadence.WEEKLY,
    )
    assert dates == [date(2024, 1, 8), date(2024, 1, 15)]


def test_monthly_grid_first_business_day() -> None:
    dates = generate_grid_dates(
        date_from=date(2024, 1, 1),
        date_to=date(2024, 3, 31),
        cadence=BacktestCadence.MONTHLY,
    )
    assert dates == [date(2024, 1, 1), date(2024, 2, 1), date(2024, 3, 1)]


@pytest.fixture
def pit_bundle() -> PITBundle:
    fred = AsyncMock()
    fred.SIGNAL_TO_SERIES = {"macro.yield_curve": "DGS10", "macro.dxy": "DTWEXBGS"}
    fred.fetch_series_pit = AsyncMock(return_value=[{"date": date(2023, 12, 1), "value": 4.1}])
    fred.status_for = lambda _s: DataQualityStatus.OK

    yfin = AsyncMock()
    yfin.fetch_ohlcv_pit = AsyncMock(
        return_value=pl.DataFrame(
            {
                "date": [date(2023, 12, 1)],
                "open": [99.0],
                "high": [101.0],
                "low": [98.0],
                "close": [100.0],
                "volume": [1_000_000],
            }
        )
    )
    yfin.status_for = lambda _s: DataQualityStatus.OK

    edgar = AsyncMock()
    edgar.fetch_form4_pit = AsyncMock(return_value=[])
    edgar.fetch_13d_13g_pit = AsyncMock(return_value=[])
    edgar.status_for = lambda _s: DataQualityStatus.OK

    fmp = AsyncMock()
    fmp.fetch_earnings_pit = AsyncMock(return_value=[])
    fmp.status_for = lambda s: (
        DataQualityStatus.STUB if s == "earnings_momentum.eps_revisions" else DataQualityStatus.OK
    )

    cboe = AsyncMock()
    cboe.fetch_putcall_pit = AsyncMock(return_value=[{"date": date(2023, 12, 1), "ratio": 0.85}])
    cboe.status_for = lambda _s: DataQualityStatus.OK

    gt = AsyncMock()
    gt.fetch_interest_pit = AsyncMock(return_value={"timeline": []})
    gt.status_for = lambda _s: DataQualityStatus.OK

    horizon = PITHorizon(as_of_date=date(2024, 1, 8))
    return PITBundle(
        horizon=horizon,
        fred=fred,
        yfin=yfin,
        edgar=edgar,
        fmp=fmp,
        cboe=cboe,
        google_trends=gt,
    )


@pytest.mark.asyncio
async def test_build_snapshot_returns_payload(pit_bundle: PITBundle) -> None:
    run_id = uuid4()
    payload = await build_snapshot(run_id, "MSFT", pit_bundle)
    assert payload.ticker == "MSFT"
    assert payload.as_of_date == date(2024, 1, 8)
    assert payload.run_id == run_id
    assert "earnings_momentum.eps_revisions" in payload.data_quality
    assert payload.data_quality["earnings_momentum.eps_revisions"] is DataQualityStatus.STUB


@pytest.mark.asyncio
async def test_build_snapshot_marks_etf_bypass(pit_bundle: PITBundle) -> None:
    payload = await build_snapshot(uuid4(), "SPY", pit_bundle)
    assert payload.decision_input.get("etf_bypass") is True


def _make_bundle(horizon: PITHorizon) -> PITBundle:
    """Build a PITBundle whose AsyncMocks return horizon-correct sample data."""
    fred = AsyncMock()
    fred.SIGNAL_TO_SERIES = {"macro.yield_curve": "DGS10"}
    fred.fetch_series_pit = AsyncMock(return_value=[{"date": horizon.cutoff, "value": 4.1}])
    fred.status_for = lambda _s: DataQualityStatus.OK

    yfin = AsyncMock()
    yfin.fetch_ohlcv_pit = AsyncMock(
        return_value=pl.DataFrame(
            {
                "date": [horizon.cutoff],
                "open": [99.0],
                "high": [101.0],
                "low": [98.0],
                "close": [100.0],
                "volume": [1_000_000],
            }
        )
    )
    yfin.status_for = lambda _s: DataQualityStatus.OK

    edgar = AsyncMock()
    edgar.fetch_form4_pit = AsyncMock(return_value=[])
    edgar.fetch_13d_13g_pit = AsyncMock(return_value=[])
    edgar.status_for = lambda _s: DataQualityStatus.OK

    fmp = AsyncMock()
    fmp.fetch_earnings_pit = AsyncMock(return_value=[])
    fmp.status_for = lambda _s: DataQualityStatus.OK

    cboe = AsyncMock()
    cboe.fetch_putcall_pit = AsyncMock(return_value=[])
    cboe.status_for = lambda _s: DataQualityStatus.OK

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


@pytest.mark.asyncio
async def test_ingest_run_skips_existing_snapshots(db_session) -> None:  # type: ignore[no-untyped-def]
    """Calling ingest_run twice with the same range must not double-write."""
    from sqlalchemy import func, select
    from src.backtest.models import BacktestRunSpec
    from src.backtest.snapshot_builder import ingest_run
    from src.db.models import BacktestSnapshotRow

    spec = BacktestRunSpec(
        date_from=date(2024, 1, 8),
        date_to=date(2024, 1, 15),
        cadence=BacktestCadence.WEEKLY,
        universe=["MSFT"],
    )

    run_meta_a = await ingest_run(spec, pit_bundle_factory=_make_bundle, db=db_session)
    count_a = await db_session.scalar(
        select(func.count())
        .select_from(BacktestSnapshotRow)
        .where(BacktestSnapshotRow.run_id == run_meta_a.id)
    )

    # Reuse the same run by passing run_id explicitly — simulates resume.
    await ingest_run(
        spec,
        pit_bundle_factory=_make_bundle,
        db=db_session,
        resume_run_id=run_meta_a.id,
    )
    count_b = await db_session.scalar(
        select(func.count())
        .select_from(BacktestSnapshotRow)
        .where(BacktestSnapshotRow.run_id == run_meta_a.id)
    )

    assert count_a == count_b == 2  # Jan 8 + Jan 15
