"""Edge-analysis primitives for backtest runs.

Pure-function metrics (Information Coefficient, hit-rate-by-sign, decile
lift) plus an async ``analyze_run`` that joins backtest decisions and
outcomes from the database and emits a structured ``EdgeReport`` with
per-signal, per-pillar, per-layer, and total-score panels.

NaNs are dropped pairwise. Functions with fewer than ``MIN_SAMPLES``
valid observations return NaN — never zero, never an exception — so
callers can render incomplete panels gracefully.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

MIN_SAMPLES_IC: int = 30
MIN_SAMPLES_DECILE: int = 50


def information_coefficient(signal: np.ndarray, forward: np.ndarray) -> tuple[float, float]:
    """Spearman rank correlation between ``signal`` and ``forward``.

    Drops NaN pairs. Returns ``(nan, nan)`` if fewer than
    ``MIN_SAMPLES_IC`` valid pairs survive.
    """
    mask = ~(np.isnan(signal) | np.isnan(forward))
    s, f = signal[mask], forward[mask]
    if s.size < MIN_SAMPLES_IC:
        return float("nan"), float("nan")
    result = spearmanr(s, f)
    return float(result.statistic), float(result.pvalue)
