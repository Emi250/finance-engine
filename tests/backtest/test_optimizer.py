"""Tests for Phase 8 weight optimizers (grid search + ridge)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from src.backtest.calibration import suggest_weights_grid, suggest_weights_ridge


def test_grid_search_weights_sum_to_one() -> None:
    """Grid search recovers a weight vector that sums to 1.0.

    Synthetic data: total = 0.5*macro - 0.2*selection + 0.7*timing + noise.
    Bands constrain weights into a non-negative simplex so the optimizer
    cannot recover the true (negative) selection coefficient exactly,
    but must still return weights that sum to 1.0.
    """
    rng = np.random.default_rng(seed=42)
    n = 200
    macro = rng.normal(size=n)
    selection = rng.normal(size=n)
    timing = rng.normal(size=n)
    noise = rng.normal(size=n) * 0.1
    forward = 0.5 * macro - 0.2 * selection + 0.7 * timing + noise

    scores = pl.DataFrame(
        {
            "macro_score": macro,
            "selection_score": selection,
            "timing_score": timing,
        }
    )
    bands = {
        "macro": (0.0, 1.0),
        "selection": (0.0, 1.0),
        "timing": (0.0, 1.0),
    }

    weights = suggest_weights_grid(scores, forward, bands, step=0.1)

    assert set(weights.keys()) == {"macro", "selection", "timing"}
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
    # Timing should dominate since it has the largest positive coefficient.
    assert weights["timing"] >= weights["macro"]
    assert weights["timing"] >= weights["selection"]


def test_grid_search_empty_bands_returns_empty() -> None:
    """Empty bands → empty dict (no keys to optimize)."""
    scores = pl.DataFrame({"macro_score": [1.0, 2.0, 3.0]})
    forward = np.array([0.1, 0.2, 0.3])
    assert suggest_weights_grid(scores, forward, bands={}) == {}


def test_ridge_normalizes_to_sum_one() -> None:
    """Ridge weights are non-negative, sum to 1, and macro > timing.

    True coefficients (0.6, 0.3, 0.1) — ridge with ``positive=True``
    should recover that ordering after normalization.
    """
    rng = np.random.default_rng(seed=7)
    n = 500
    X = rng.normal(size=(n, 3))
    true_coefs = np.array([0.6, 0.3, 0.1])
    y = X @ true_coefs + rng.normal(size=n) * 0.05

    weights = suggest_weights_ridge(X, y, names=["macro", "selection", "timing"], alpha=1.0)

    assert set(weights.keys()) == {"macro", "selection", "timing"}
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(w >= 0.0 for w in weights.values())
    assert weights["macro"] > weights["timing"]


def test_ridge_degenerate_fallback_is_uniform() -> None:
    """When all features have zero correlation with y, ridge clamps to
    zero coefficients and we fall back to uniform weights."""
    rng = np.random.default_rng(seed=0)
    n = 50
    # All-zero features → all coefficients exactly zero.
    X = np.zeros((n, 3))
    y = rng.normal(size=n)

    weights = suggest_weights_ridge(X, y, names=["a", "b", "c"], alpha=1.0)

    assert weights == {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}
