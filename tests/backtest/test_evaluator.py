"""Tests for the evaluator (Pass 3) — pure compute_outcome function."""

from __future__ import annotations

from datetime import date

import pytest
from src.backtest.evaluator import compute_outcome

# ----- Task 6.1: compute_outcome (pure) -----


def test_buy_hits_when_alpha_positive() -> None:
    out = compute_outcome(
        action="BUY",
        entry_price=100.0,
        target_price=110.0,
        spy_entry=400.0,
        spy_target=402.0,
        window_days=30,
        target_date=date(2024, 2, 7),
        truncated=False,
    )
    assert out.ticker_return == pytest.approx(0.10)
    assert out.spy_return == pytest.approx(0.005)
    assert out.alpha == pytest.approx(0.095, abs=1e-3)
    assert out.hit is True
    assert out.truncated is False


def test_sell_hits_when_underperforms() -> None:
    out = compute_outcome(
        action="SELL",
        entry_price=100.0,
        target_price=95.0,
        spy_entry=400.0,
        spy_target=410.0,
        window_days=30,
        target_date=date(2024, 2, 7),
        truncated=False,
    )
    # ticker_return=-0.05, spy_return=+0.025, alpha=-0.075 → SELL hit (alpha < -0.01).
    assert out.hit is True


def test_hold_threshold() -> None:
    out = compute_outcome(
        action="HOLD",
        entry_price=100.0,
        target_price=102.0,
        spy_entry=400.0,
        spy_target=402.0,
        window_days=30,
        target_date=date(2024, 2, 7),
        truncated=False,
    )
    # ticker_return=0.02, spy_return=0.005, alpha=0.015 → |alpha|=0.015 < 0.02 → hit.
    # HOLD = correct iff |alpha| < HOLD-band threshold (±2pp).
    assert out.hit is True


def test_truncated_window_returns_none_metrics() -> None:
    out = compute_outcome(
        action="BUY",
        entry_price=100.0,
        target_price=None,
        spy_entry=400.0,
        spy_target=None,
        window_days=90,
        target_date=date(2025, 1, 1),
        truncated=True,
    )
    assert out.truncated is True
    assert out.ticker_return is None
    assert out.spy_return is None
    assert out.alpha is None
    assert out.hit is None
    assert out.price_at_entry == 100.0
    assert out.price_at_target is None
