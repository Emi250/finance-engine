"""Tests for backtest calibration metrics."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from uuid import UUID

import numpy as np
import pytest
import pytest_asyncio
from src.backtest.calibration import (
    EdgeReport,
    analyze_run,
    decile_lift,
    hit_rate_by_sign,
    information_coefficient,
)


def test_ic_perfect_signal_is_one() -> None:
    signal = np.array([0.1, 0.5, 0.9, -0.3, -0.7] * 7)  # 35 obs, monotonic
    forward = np.array([0.01, 0.02, 0.03, -0.005, -0.01] * 7)
    ic, p = information_coefficient(signal, forward)
    assert ic == pytest.approx(1.0, abs=1e-6)
    assert p < 0.05


def test_ic_random_is_near_zero() -> None:
    rng = np.random.default_rng(seed=42)
    signal = rng.normal(size=500)
    forward = rng.normal(size=500)
    ic, _ = information_coefficient(signal, forward)
    assert abs(ic) < 0.15


def test_ic_drops_nan_pairs() -> None:
    # 4 raw obs; after pairwise NaN drop, only 2 valid → below MIN_SAMPLES_IC.
    signal = np.array([0.5, np.nan, -0.2, 0.3])
    forward = np.array([0.02, 0.01, -0.005, np.nan])
    ic, p = information_coefficient(signal, forward)
    # Insufficient samples → (nan, nan).
    assert np.isnan(ic)
    assert np.isnan(p)


# ----- Task 7.2: hit_rate_by_sign + decile_lift -----


def test_hit_rate_perfect_sign_match() -> None:
    signal = np.array([1.0, -0.5, 0.7, -0.2])
    excess = np.array([0.02, -0.01, 0.03, -0.005])
    assert hit_rate_by_sign(signal, excess) == pytest.approx(1.0)


def test_decile_lift_monotonic_signal() -> None:
    rng = np.random.default_rng(seed=0)
    signal = rng.normal(size=500)
    forward = 0.5 * signal + rng.normal(size=500) * 0.01
    lift = decile_lift(signal, forward)
    assert lift > 0


# ----- Task 7.3: analyze_run -----


async def _seed_run_with_outcomes(db_session, n: int = 40) -> UUID:  # type: ignore[no-untyped-def]
    """Seed a backtest run with ``n`` decisions + 60d outcomes.

    Each row carries a numeric ``macro.yield_curve`` signal and a pillars
    payload containing a ``smart_money`` pillar with status="ok" plus a
    matching alpha-style outcome so the IC is computable.
    """
    from src.db.models import (
        BacktestDecisionRow,
        BacktestOutcomeRow,
        BacktestRunRow,
        BacktestSnapshotRow,
    )

    run = BacktestRunRow(
        started_at=datetime.now(UTC),
        date_from=date(2024, 1, 1),
        date_to=date(2024, 12, 31),
        cadence="weekly",
        universe=["MSFT"],
        weights_version="live-default",
        engine_version="test",
        status="completed",
    )
    db_session.add(run)
    await db_session.flush()

    rng = np.random.default_rng(seed=7)
    for i in range(n):
        as_of = date(2024, 1, 1) + timedelta(days=i * 7)
        yield_curve_val = float(rng.normal())
        smart_money_score = float(yield_curve_val * 0.5 + rng.normal() * 0.1)
        ticker_ret = float(yield_curve_val * 0.02 + rng.normal() * 0.005)
        spy_ret = float(rng.normal() * 0.003)
        snap = BacktestSnapshotRow(
            run_id=run.id,
            ticker=f"T{i:02d}",  # unique ticker per row → satisfies unique constraint
            as_of_date=as_of,
            decision_input={"macro.yield_curve": yield_curve_val, "etf_bypass": False},
            data_quality={"macro.yield_curve": "ok"},
            built_at=datetime.now(UTC),
        )
        db_session.add(snap)
        await db_session.flush()
        dec = BacktestDecisionRow(
            snapshot_id=snap.id,
            run_id=run.id,
            ticker=f"T{i:02d}",
            as_of_date=as_of,
            layer1_score=yield_curve_val * 0.3,
            layer2_score=smart_money_score,
            layer3_score=float(rng.normal() * 0.4),
            total_score=yield_curve_val * 0.5,
            action="BUY",
            pillars={
                "selection": [
                    {
                        "pillar": "smart_money",
                        "score": smart_money_score,
                        "metadata": {"status": "ok"},
                    }
                ]
            },
            decided_at=datetime.now(UTC),
        )
        db_session.add(dec)
        await db_session.flush()
        db_session.add(
            BacktestOutcomeRow(
                decision_id=dec.id,
                run_id=run.id,
                window_days=60,
                target_date=as_of + timedelta(days=60),
                price_at_entry=100.0,
                price_at_target=100.0 * (1 + ticker_ret),
                spy_return=spy_ret,
                ticker_return=ticker_ret,
                alpha=ticker_ret - spy_ret,
                hit=ticker_ret > spy_ret,
                truncated=False,
            )
        )
    await db_session.commit()
    return run.id


@pytest_asyncio.fixture
async def run_with_outcomes(db_session) -> UUID:  # type: ignore[no-untyped-def]
    return await _seed_run_with_outcomes(db_session, n=40)


@pytest.mark.asyncio
async def test_analyze_run_produces_signal_metrics(  # type: ignore[no-untyped-def]
    db_session, run_with_outcomes: UUID
) -> None:
    report: EdgeReport = await analyze_run(run_with_outcomes, db=db_session)
    assert "macro.yield_curve" in report.per_signal
    yc = report.per_signal["macro.yield_curve"]
    assert yc.coverage == pytest.approx(1.0)
    assert yc.n_samples == 40
    # Signal designed to correlate positively with alpha → IC should be > 0.
    assert not np.isnan(yc.ic)
    assert yc.ic > 0

    assert "smart_money" in report.per_pillar
    assert report.per_pillar["smart_money"].coverage == pytest.approx(1.0)

    assert set(report.per_layer.keys()) == {"macro", "selection", "timing"}
    assert all(edge.coverage == pytest.approx(1.0) for edge in report.per_layer.values())

    assert report.total_score.coverage == pytest.approx(1.0)
    assert report.total_score.n_samples == 40
    assert report.metadata["forward_window"] == 60
    assert report.metadata["n_rows"] == 40


@pytest.mark.asyncio
async def test_analyze_run_handles_empty_run(db_session) -> None:  # type: ignore[no-untyped-def]
    from src.db.models import BacktestRunRow

    run = BacktestRunRow(
        started_at=datetime.now(UTC),
        date_from=date(2024, 1, 1),
        date_to=date(2024, 12, 31),
        cadence="weekly",
        universe=["MSFT"],
        weights_version="live-default",
        engine_version="test",
        status="completed",
    )
    db_session.add(run)
    await db_session.commit()

    report = await analyze_run(run.id, db=db_session)
    assert report.per_signal == {}
    assert report.per_pillar == {}
    assert np.isnan(report.total_score.ic)
    assert report.metadata["n_rows"] == 0
