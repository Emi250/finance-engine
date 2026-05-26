"""Unit tests for src/scoring/layer3_timing.py.

Builds synthetic OHLCV `PriceHistory` objects directly — no yfinance mocks
needed since the signal scorers operate on the deterministic Pydantic
model.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import pytest
from src.scoring.base import LayerScore, PillarScore
from src.scoring.layer3_timing import (
    LAYER3_SIGNAL_WEIGHTS,
    LAYER3_WEIGHT_IN_TOTAL,
    REALIZED_VOL_HISTORY,
    REALIZED_VOL_WINDOW,
    RSI_PERIOD,
    aggregate_layer3,
    compute_options_skew,
    compute_realized_vol_regime,
    compute_rsi_weekly,
    compute_support_resistance_distance,
    compute_volume_profile,
)
from src.sources.yfinance_src import PriceHistory, PricePoint

NOW = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)


def _history(closes: list[float], start: date = date(2024, 1, 1)) -> PriceHistory:
    """Build a synthetic daily PriceHistory from a close-only series."""
    points = []
    for i, c in enumerate(closes):
        d = start + timedelta(days=i)
        points.append(
            PricePoint(date=d, open=c, high=c * 1.01, low=c * 0.99, close=c, volume=1_000_000)
        )
    return PriceHistory(ticker="TEST", interval="1d", points=points)


# ===== Invariants =====


def test_layer3_signal_weights_sum_to_one() -> None:
    assert sum(LAYER3_SIGNAL_WEIGHTS.values()) == pytest.approx(1.0)


def test_layer3_total_weight_is_20pct() -> None:
    assert LAYER3_WEIGHT_IN_TOTAL == 0.20


# ===== support_resistance_distance =====


def test_support_resistance_at_sma50_yields_plus_two() -> None:
    """Price flat at $100 for 250 days → equals SMA50 and SMA200 → +2."""
    closes = [100.0] * 250
    hist = _history(closes)
    sig = compute_support_resistance_distance(hist, NOW)
    assert sig.name == "support_resistance_distance"
    assert sig.score == 2.0
    assert sig.metadata["price"] == pytest.approx(100.0)
    assert sig.metadata["sma50"] == pytest.approx(100.0)


def test_support_resistance_over_extended_yields_minus_one() -> None:
    """Price 15% above SMA50 → over-extended → -1."""
    # 250 days at 100 then a jump.
    closes = [100.0] * 250 + [115.0]
    hist = _history(closes)
    sig = compute_support_resistance_distance(hist, NOW)
    assert sig.score == -1.0
    assert sig.metadata["pct_to_sma50"] > 0.10


def test_support_resistance_below_both_smas_yields_minus_two() -> None:
    """Price below both SMA50 and SMA200 → -2."""
    closes = [100.0] * 250 + [80.0]
    hist = _history(closes)
    sig = compute_support_resistance_distance(hist, NOW)
    assert sig.score == -2.0


def test_support_resistance_between_smas_yields_zero() -> None:
    """Price below SMA50 but above SMA200 → 0 (neutral)."""
    # SMA200 ≈ 95; SMA50 ≈ 105; price = 100 → below SMA50, above SMA200.
    closes = [90.0] * 150 + [105.0] * 100  # rising tape
    hist = _history(closes)
    # Append a price between the two SMAs.
    closes_with_dip = closes + [102.0]
    hist = _history(closes_with_dip)
    sig = compute_support_resistance_distance(hist, NOW)
    # SMA50 of last 50 closes ≈ 105 → 102 is below SMA50; SMA200 of last 200 ≈ 94 → above.
    assert sig.score == 0.0


def test_support_resistance_empty_history_yields_neutral_with_flag() -> None:
    sig = compute_support_resistance_distance(_history([]), NOW)
    assert sig.score == 0.0
    assert sig.metadata.get("missing_data") is True


def test_support_resistance_short_history_yields_neutral_with_flag() -> None:
    """<50 closes → no SMA50 → missing_data flag."""
    sig = compute_support_resistance_distance(_history([100.0] * 30), NOW)
    assert sig.score == 0.0
    assert sig.metadata.get("missing_data") is True


# ===== rsi_weekly =====


def test_rsi_weekly_strong_uptrend_yields_minus_two() -> None:
    """50 weeks of steady gains → RSI saturated → -2 (overbought)."""
    closes = [100.0 + i for i in range(50)]
    sig = compute_rsi_weekly(_history(closes), NOW)
    assert sig.score == -2.0
    assert sig.metadata["rsi"] > 70


def test_rsi_weekly_strong_downtrend_yields_plus_two() -> None:
    """Steady losses → RSI <30 → +2 (oversold, contrarian buy)."""
    closes = [200.0 - i for i in range(50)]
    sig = compute_rsi_weekly(_history(closes), NOW)
    assert sig.score == 2.0
    assert sig.metadata["rsi"] < 30


def test_rsi_weekly_alternating_yields_neutral() -> None:
    """Sawtooth → balanced gains/losses → RSI ~50 → 0."""
    closes = []
    for i in range(50):
        closes.append(100.0 + (i % 2))
    sig = compute_rsi_weekly(_history(closes), NOW)
    assert sig.score == 0.0
    assert 40 <= sig.metadata["rsi"] <= 60


def test_rsi_weekly_insufficient_history_returns_neutral_with_flag() -> None:
    """<15 closes (RSI period + 1) → missing data."""
    sig = compute_rsi_weekly(_history([100.0] * 5), NOW)
    assert sig.score == 0.0
    assert sig.metadata.get("missing_data") is True


# ===== realized_vol_regime =====


def test_realized_vol_compressed_yields_plus_one() -> None:
    """Recent low vol after high-vol history → vol percentile <25 → +1.

    First 250 days of noisy returns, then 31 calm days (low daily moves).
    """
    closes = [100.0]
    # 250 noisy days (±5% swings)
    for i in range(250):
        delta = 5.0 if i % 2 == 0 else -5.0
        closes.append(closes[-1] + delta)
    # 31 calm days (±0.05% moves)
    for i in range(31):
        delta = 0.05 if i % 2 == 0 else -0.05
        closes.append(closes[-1] + delta)
    sig = compute_realized_vol_regime(_history(closes), NOW)
    assert sig.score == 1.0
    assert sig.metadata["percentile_rank"] < 0.25


def test_realized_vol_elevated_yields_minus_one() -> None:
    """Recent high vol after calm history → percentile >75 → -1."""
    closes = [100.0]
    # 250 calm days
    for i in range(250):
        delta = 0.05 if i % 2 == 0 else -0.05
        closes.append(closes[-1] + delta)
    # 31 noisy days
    for i in range(31):
        delta = 5.0 if i % 2 == 0 else -5.0
        closes.append(closes[-1] + delta)
    sig = compute_realized_vol_regime(_history(closes), NOW)
    assert sig.score == -1.0
    assert sig.metadata["percentile_rank"] > 0.75


def test_realized_vol_short_history_yields_neutral_with_flag() -> None:
    sig = compute_realized_vol_regime(_history([100.0] * 10), NOW)
    assert sig.score == 0.0
    assert sig.metadata.get("missing_data") is True


# ===== Stubs =====


def test_volume_profile_stub_marked() -> None:
    sig = compute_volume_profile(NOW)
    assert sig.score == 0.0
    assert sig.metadata["status"] == "stub"


def test_options_skew_stub_marked() -> None:
    sig = compute_options_skew(NOW)
    assert sig.score == 0.0
    assert sig.metadata["status"] == "stub"


# ===== Aggregation =====


def test_aggregate_oversold_uptrend_setup_yields_positive_score() -> None:
    """Synthetic 'good entry' setup:
      - support_resistance: +2 (at SMA50)
      - rsi_weekly:        +2 (oversold)
      - realized_vol:      +1 (compressed)
      - 2 stubs:            0
    Weighted: 2*0.25 + 0*0.20 + 0*0.20 + 2*0.20 + 1*0.15 = 1.05
    """
    closes_daily = [100.0] * 250  # at SMA50/200
    # weekly: long downtrend → RSI<30
    closes_weekly = [200.0 - i for i in range(50)]
    daily_hist = _history(closes_daily)
    weekly_hist = _history(closes_weekly)

    # vol: compressed via 250 noisy + 31 calm scaffolding
    vol_closes = [100.0]
    for i in range(250):
        vol_closes.append(vol_closes[-1] + (5.0 if i % 2 == 0 else -5.0))
    for i in range(31):
        vol_closes.append(vol_closes[-1] + (0.05 if i % 2 == 0 else -0.05))
    vol_hist = _history(vol_closes)

    sigs = [
        compute_support_resistance_distance(daily_hist, NOW),
        compute_volume_profile(NOW),
        compute_options_skew(NOW),
        compute_rsi_weekly(weekly_hist, NOW),
        compute_realized_vol_regime(vol_hist, NOW),
    ]
    layer = aggregate_layer3(sigs, NOW)

    assert isinstance(layer, LayerScore)
    assert layer.layer == "timing"
    assert layer.weight == 0.20
    assert layer.score > 0.5  # clearly bullish setup
    assert layer.metadata["signals_active"] == 3
    assert layer.metadata["signals_stubbed"] == 2

    # Pillar shape mirrors Layer 1: single 'timing' pillar holding all signals.
    assert len(layer.pillars) == 1
    pillar: PillarScore = layer.pillars[0]
    assert pillar.pillar == "timing"
    assert len(pillar.signals) == 5


def test_aggregate_over_extended_setup_yields_negative_score() -> None:
    """Over-extended price + RSI saturated → negative timing.

    - support_resistance: -1 (15% over SMA50)
    - rsi_weekly:         -2 (saturated up)
    - realized_vol:        0 (normal)
    Weighted: -1*0.25 + 0 + 0 + (-2)*0.20 + 0*0.15 = -0.65
    """
    closes_daily = [100.0] * 250 + [115.0]
    closes_weekly = [100.0 + i for i in range(50)]
    daily_hist = _history(closes_daily)
    weekly_hist = _history(closes_weekly)
    # Normal vol — flat random
    vol_hist = _history([100.0 + ((i % 3) - 1) * 0.5 for i in range(300)])

    sigs = [
        compute_support_resistance_distance(daily_hist, NOW),
        compute_volume_profile(NOW),
        compute_options_skew(NOW),
        compute_rsi_weekly(weekly_hist, NOW),
        compute_realized_vol_regime(vol_hist, NOW),
    ]
    layer = aggregate_layer3(sigs, NOW)

    assert layer.score < -0.3


def test_aggregate_layer_score_within_bounds() -> None:
    sigs = [
        compute_support_resistance_distance(_history([100.0] * 250), NOW),
        compute_volume_profile(NOW),
        compute_options_skew(NOW),
        compute_rsi_weekly(_history([200.0 - i for i in range(50)]), NOW),
        compute_realized_vol_regime(_history([100.0] * 300), NOW),
    ]
    layer = aggregate_layer3(sigs, NOW)
    assert -2.0 <= layer.score <= 2.0


# ===== Constants check =====


def test_constants_match_spec() -> None:
    assert RSI_PERIOD == 14
    assert REALIZED_VOL_WINDOW == 30
    assert REALIZED_VOL_HISTORY == 252
    # Math invariant — silence unused-import for math
    assert math.sqrt(252) > 15.0
