"""Regression + behavior tests for the additive `weights_override` kwarg.

The first test pins down the non-negotiable invariant: passing
`weights_override=None` (the default) must produce byte-identical output to
omitting the kwarg entirely. A regression here breaks live decisions.

The second test exercises the non-None top-level layer-weights path: shifting
the macro/selection/timing mix must actually change the total_score.

The third test exercises the per-layer signal-weight override path: rebalancing
the Layer 3 signal weights must change the layer's score (and therefore the
total). This proves the override flows through `_run_layers` → `compute_layer3`
→ `aggregate_layer3` rather than stopping at the top-level aggregator.
"""

from __future__ import annotations

import pytest
from src.scoring.decision_engine import compute_decision

from tests.scoring.fixtures import build_minimal_sources


@pytest.mark.asyncio
async def test_weights_override_none_is_identical() -> None:
    fred, yfin, oi = build_minimal_sources(ticker="MSFT")
    dec_a, raw_a, _ = await compute_decision(
        "MSFT", fred=fred, yfin=yfin, openinsider=oi, persist=False
    )

    fred2, yfin2, oi2 = build_minimal_sources(ticker="MSFT")
    dec_b, raw_b, _ = await compute_decision(
        "MSFT",
        fred=fred2,
        yfin=yfin2,
        openinsider=oi2,
        persist=False,
        weights_override=None,
    )

    assert dec_a.total_score == dec_b.total_score
    assert dec_a.action == dec_b.action
    assert dec_a.confidence == dec_b.confidence
    assert raw_a == raw_b


@pytest.mark.asyncio
async def test_layer_weight_override_changes_total_score() -> None:
    from src.backtest.weights_config import WeightsConfig

    fred, yfin, oi = build_minimal_sources(ticker="MSFT")
    base, _, _ = await compute_decision("MSFT", fred=fred, yfin=yfin, openinsider=oi, persist=False)

    fred2, yfin2, oi2 = build_minimal_sources(ticker="MSFT")
    overridden, _, _ = await compute_decision(
        "MSFT",
        fred=fred2,
        yfin=yfin2,
        openinsider=oi2,
        persist=False,
        weights_override=WeightsConfig(
            layer_weights={"macro": 0.10, "selection": 0.10, "timing": 0.80}
        ),
    )
    assert base.total_score != overridden.total_score


@pytest.mark.asyncio
async def test_layer3_signal_weight_override_changes_timing_layer_score() -> None:
    """Reweighting Layer 3 signals must actually change Layer 3's score.

    Production weights spread 0.55 across the two implemented daily-based
    signals (support_resistance_distance=0.25, realized_vol_regime=0.15) plus
    rsi_weekly=0.20. Shifting all weight onto realized_vol_regime, which the
    fixture's flat-price history scores as 0, drives the layer to ~0 while the
    baseline lands above 0 from the +2 support_resistance_distance score.
    """
    from src.backtest.weights_config import WeightsConfig

    fred, yfin, oi = build_minimal_sources(ticker="MSFT")
    base, _, _ = await compute_decision("MSFT", fred=fred, yfin=yfin, openinsider=oi, persist=False)
    base_timing = next(layer for layer in base.layers if layer.layer == "timing")

    fred2, yfin2, oi2 = build_minimal_sources(ticker="MSFT")
    overridden, _, _ = await compute_decision(
        "MSFT",
        fred=fred2,
        yfin=yfin2,
        openinsider=oi2,
        persist=False,
        weights_override=WeightsConfig(
            layer3_signal_weights={
                "support_resistance_distance": 0.0,
                "volume_profile": 0.0,
                "options_skew": 0.0,
                "rsi_weekly": 0.0,
                "realized_vol_regime": 1.0,
            }
        ),
    )
    overridden_timing = next(layer for layer in overridden.layers if layer.layer == "timing")

    assert base_timing.score != overridden_timing.score
