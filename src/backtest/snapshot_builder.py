"""Snapshot builder — Pass 1 of the backtest pipeline.

For each (ticker, as_of_date) in the grid, ask the PIT wrappers for
the data each layer needs and assemble a `DecisionInput`-shaped dict
that Pass 2 will feed back through `compute_decision()`.
"""

from __future__ import annotations

from datetime import date, timedelta

from src.backtest.models import BacktestCadence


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
