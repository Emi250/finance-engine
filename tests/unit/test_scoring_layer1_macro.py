"""Unit tests for src/scoring/layer1_macro.py.

Strategy: each per-signal threshold table is verified with values that fall
unambiguously into each of the 5 buckets, plus boundary values (the SPEC's
intervals are left-open right-closed for descending tables, left-closed for
ascending — get this right or scores leak across buckets in production).

Aggregate tests use known-input fixtures to assert the regime classification
end-to-end ("yield curve inverted + spreads widening + ISM contracting →
risk_off"), per the prompt's "fixtures de inputs conocidos" requirement.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from src.scoring.base import LayerScore
from src.scoring.layer1_macro import (
    LAYER1_SIGNALS,
    LAYER1_TOTAL_WEIGHT,
    REGIMES,
    classify_regime,
    compute_layer1,
    position_size_band,
    score_signal,
)

NOW = datetime(2026, 5, 25, 12, 0, 0)


# ===== Invariants =====


def test_six_signals_with_correct_weights() -> None:
    """SPEC §5 specifies exactly 6 signals; weights must sum to 1.0."""
    assert set(LAYER1_SIGNALS.keys()) == {
        "yield_curve_2s10s",
        "hy_spreads",
        "nfci",
        "ism_pmi",
        "vix",
        "dxy_trend",
    }
    assert sum(s.weight for s in LAYER1_SIGNALS.values()) == pytest.approx(1.0)


def test_layer1_total_weight_matches_spec_macro_30pct() -> None:
    assert LAYER1_TOTAL_WEIGHT == 0.30


def test_five_regimes_per_spec() -> None:
    assert {r.name for r in REGIMES} == {
        "risk_on_strong",
        "risk_on",
        "neutral",
        "defensive",
        "risk_off",
    }


# ===== Per-signal threshold tables (SPEC §5) =====
#
# Verifying with values that unambiguously land in each bucket. The signals
# below use the SPEC bracket conventions exactly.


@pytest.mark.parametrize(
    ("bp", "expected"),
    [
        (200.0, 2),  # very steep
        (100.5, 2),  # just above +100bp
        (100.0, 1),  # boundary: 50 < x <= 100 → 1
        (75.0, 1),
        (50.0, 0),  # boundary: 0 < x <= 50 → 0
        (25.0, 0),
        (0.0, -1),  # boundary: -50 < x <= 0 → -1
        (-25.0, -1),
        (-50.0, -2),  # boundary: x <= -50 → -2
        (-100.0, -2),  # deep inversion
    ],
)
def test_yield_curve_thresholds(bp: float, expected: int) -> None:
    s = score_signal("yield_curve_2s10s", bp, NOW)
    assert s.score == float(expected)


@pytest.mark.parametrize(
    ("bp", "expected"),
    [
        (200.0, 2),  # < 350
        (349.9, 2),
        (350.0, 1),  # 350 <= x < 450
        (449.9, 1),
        (450.0, 0),  # 450 <= x < 550
        (549.9, 0),
        (550.0, -1),  # 550 <= x < 650
        (649.9, -1),
        (650.0, -2),  # x >= 650
        (1000.0, -2),
    ],
)
def test_hy_spreads_thresholds(bp: float, expected: int) -> None:
    s = score_signal("hy_spreads", bp, NOW)
    assert s.score == float(expected)


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (-1.0, 2),
        (-0.6, 2),  # < -0.5
        (-0.5, 1),  # -0.5 <= x < 0
        (-0.1, 1),
        (0.0, 0),  # 0 <= x < 0.25
        (0.24, 0),
        (0.25, -1),  # 0.25 <= x < 0.5
        (0.49, -1),
        (0.5, -2),  # x >= 0.5
        (2.0, -2),
    ],
)
def test_nfci_thresholds(x: float, expected: int) -> None:
    s = score_signal("nfci", x, NOW)
    assert s.score == float(expected)


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (60.0, 2),
        (55.1, 2),
        (55.0, 1),  # boundary: 50 < x <= 55 → 1
        (50.1, 1),
        (50.0, 0),  # boundary: 48 <= x <= 50 → 0
        (48.0, 0),
        (47.9, -1),  # boundary: 45 <= x < 48 → -1
        (45.0, -1),
        (44.9, -2),
        (40.0, -2),
    ],
)
def test_ism_pmi_thresholds(x: float, expected: int) -> None:
    s = score_signal("ism_pmi", x, NOW)
    assert s.score == float(expected)


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (10.0, 2),
        (14.9, 2),
        (15.0, 1),  # 15 <= x < 20
        (19.9, 1),
        (20.0, 0),  # 20 <= x < 25
        (24.9, 0),
        (25.0, -1),  # 25 <= x < 30
        (29.9, -1),
        (30.0, -2),
        (50.0, -2),
    ],
)
def test_vix_thresholds(x: float, expected: int) -> None:
    s = score_signal("vix", x, NOW)
    assert s.score == float(expected)


@pytest.mark.parametrize(
    ("pct", "expected"),
    [
        (-10.0, 2),
        (-5.1, 2),
        (-5.0, 1),  # -5 <= pct < -1
        (-1.1, 1),
        (-1.0, 0),  # -1 <= pct < 1
        (0.0, 0),
        (0.9, 0),
        (1.0, -1),  # 1 <= pct < 5
        (4.9, -1),
        (5.0, -2),
        (10.0, -2),
    ],
)
def test_dxy_trend_thresholds(pct: float, expected: int) -> None:
    s = score_signal("dxy_trend", pct, NOW)
    assert s.score == float(expected)


# ===== Signal metadata =====


def test_score_signal_attaches_unit_and_source() -> None:
    s = score_signal("vix", 18.0, NOW)
    assert s.source == "yfinance:^VIX"
    assert s.weight == 0.15
    assert s.metadata["unit"] == "points"


def test_score_signal_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="unknown Layer 1 signal"):
        score_signal("dogecoin_sentiment", 1.0, NOW)


# ===== Regime classification =====


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (2.0, "risk_on_strong"),
        (1.5, "risk_on_strong"),
        (1.0, "risk_on_strong"),  # boundary inclusive at low end of risk_on_strong
        (0.99, "risk_on"),
        (0.5, "risk_on"),
        (0.3, "risk_on"),  # boundary inclusive
        (0.29, "neutral"),
        (0.0, "neutral"),
        (-0.3, "neutral"),  # low-inclusive: -0.3 is start of neutral
        (-0.31, "defensive"),  # just below neutral → defensive
        (-0.5, "defensive"),
        (-0.99, "defensive"),
        (-1.0, "defensive"),  # low-inclusive: -1.0 is start of defensive
        (-1.01, "risk_off"),
        (-1.5, "risk_off"),
        (-2.0, "risk_off"),
    ],
)
def test_classify_regime(score: float, expected: str) -> None:
    assert classify_regime(score) == expected


def test_position_size_band_per_regime() -> None:
    assert position_size_band("risk_on_strong") == "80-100%"
    assert position_size_band("risk_on") == "60-80%"
    assert position_size_band("neutral") == "40-60%"
    assert position_size_band("defensive") == "20-40%"
    assert position_size_band("risk_off") == "0-20%"


def test_position_size_band_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unknown regime"):
        position_size_band("euphoric")


# ===== Aggregate scoring — fixtures of known inputs =====


def _neutral_inputs() -> dict[str, float | None]:
    """All 6 signals exactly at score=0."""
    return {
        "yield_curve_2s10s": 25.0,  # 0 < x <= 50 → 0
        "hy_spreads": 500.0,  # 450 <= x < 550 → 0
        "nfci": 0.10,  # 0 <= x < 0.25 → 0
        "ism_pmi": 49.0,  # 48 <= x <= 50 → 0
        "vix": 22.0,  # 20 <= x < 25 → 0
        "dxy_trend": 0.0,  # -1 <= pct < 1 → 0
    }


def _risk_on_strong_inputs() -> dict[str, float | None]:
    """All signals at score=2."""
    return {
        "yield_curve_2s10s": 150.0,
        "hy_spreads": 300.0,
        "nfci": -1.0,
        "ism_pmi": 60.0,
        "vix": 12.0,
        "dxy_trend": -10.0,
    }


def _risk_off_inputs() -> dict[str, float | None]:
    """SPEC's recession-flag scenario: inverted curve + widening spreads + ISM
    contraction + VIX spiking + tight financial conditions + strong dollar."""
    return {
        "yield_curve_2s10s": -75.0,  # deep inversion → -2
        "hy_spreads": 700.0,  # blown out → -2
        "nfci": 0.6,  # tight → -2
        "ism_pmi": 44.0,  # contraction → -2
        "vix": 35.0,  # panic → -2
        "dxy_trend": 7.0,  # strong dollar → -2
    }


def test_compute_layer1_all_neutral_yields_neutral_regime() -> None:
    layer = compute_layer1(_neutral_inputs(), NOW)
    assert isinstance(layer, LayerScore)
    assert layer.score == pytest.approx(0.0)
    assert layer.regime == "neutral"
    assert layer.layer == "macro"
    assert layer.weight == 0.30
    assert len(layer.pillars) == 1
    assert layer.pillars[0].pillar == "macro"
    assert len(layer.pillars[0].signals) == 6


def test_compute_layer1_all_positive_yields_risk_on_strong() -> None:
    layer = compute_layer1(_risk_on_strong_inputs(), NOW)
    assert layer.score == pytest.approx(2.0)
    assert layer.regime == "risk_on_strong"


def test_compute_layer1_inverted_curve_scenario_yields_risk_off() -> None:
    layer = compute_layer1(_risk_off_inputs(), NOW)
    assert layer.score == pytest.approx(-2.0)
    assert layer.regime == "risk_off"


def test_compute_layer1_mixed_signals_lands_in_correct_regime() -> None:
    """3 positive + 3 negative signals with mixed weights → near-neutral score."""
    raw: dict[str, float | None] = {
        "yield_curve_2s10s": 150.0,  # +2 (weight 0.20)
        "hy_spreads": 300.0,  # +2 (weight 0.20)
        "nfci": -1.0,  # +2 (weight 0.20)
        "ism_pmi": 44.0,  # -2 (weight 0.15)
        "vix": 35.0,  # -2 (weight 0.15)
        "dxy_trend": 7.0,  # -2 (weight 0.10)
    }
    # 0.60 * 2 + 0.40 * -2 = 0.4
    layer = compute_layer1(raw, NOW)
    assert layer.score == pytest.approx(0.4)
    assert layer.regime == "risk_on"


# ===== Missing-signal handling (re-normalization per user choice) =====


def test_compute_layer1_skips_missing_signal() -> None:
    raw = _neutral_inputs()
    raw["ism_pmi"] = None  # simulate FMP source not wired yet
    layer = compute_layer1(raw, NOW)
    # All present signals still neutral → score stays 0
    assert layer.score == pytest.approx(0.0)
    assert layer.regime == "neutral"
    # Only 5 signals are present in the pillar
    assert len(layer.pillars[0].signals) == 5
    assert {s.name for s in layer.pillars[0].signals} == {
        "yield_curve_2s10s",
        "hy_spreads",
        "nfci",
        "vix",
        "dxy_trend",
    }


def test_compute_layer1_renormalizes_weights_when_signal_missing() -> None:
    """All present signals at +1, one absent → renormalized score should be 1.0
    (not 0.85, which is what raw weighted sum would give)."""
    raw: dict[str, float | None] = {
        "yield_curve_2s10s": 75.0,  # +1
        "hy_spreads": 400.0,  # +1
        "nfci": -0.25,  # +1
        "ism_pmi": 52.0,  # +1
        "vix": None,  # missing — weight 0.15 drops out
        "dxy_trend": -3.0,  # +1
    }
    layer = compute_layer1(raw, NOW)
    assert layer.score == pytest.approx(1.0)
    assert layer.regime == "risk_on_strong"


def test_compute_layer1_treats_absent_key_as_missing() -> None:
    raw = _neutral_inputs()
    del raw["vix"]
    layer = compute_layer1(raw, NOW)
    assert len(layer.pillars[0].signals) == 5
    assert "vix" not in {s.name for s in layer.pillars[0].signals}


def test_compute_layer1_with_all_signals_missing_raises() -> None:
    with pytest.raises(ValueError, match="at least one present signal"):
        compute_layer1({}, NOW)


def test_compute_layer1_with_all_none_values_raises() -> None:
    raw: dict[str, float | None] = dict.fromkeys(LAYER1_SIGNALS, None)
    with pytest.raises(ValueError, match="at least one present signal"):
        compute_layer1(raw, NOW)
