"""Tests for the snapshot builder (Pass 1)."""

from __future__ import annotations

from datetime import date

from src.backtest.models import BacktestCadence
from src.backtest.snapshot_builder import generate_grid_dates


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
