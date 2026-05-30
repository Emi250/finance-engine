"""Tests for backtest calibration metrics."""

from __future__ import annotations

import numpy as np
import pytest
from src.backtest.calibration import (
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
