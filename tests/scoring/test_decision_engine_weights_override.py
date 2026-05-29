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
from src.backtest.weights_config import WeightsConfig
from src.scoring.decision_engine import compute_decision

from tests.scoring.fixtures import build_minimal_sources


def _strip_timestamps(obj: object) -> object:
    """Recursively drop wall-clock fields so structural diffs aren't masked.

    `Signal.timestamp` and `LayerScore.computed_at` are stamped from
    `datetime.now(UTC)` inside `run_layer1` and friends regardless of any
    `as_of` we pass, so two back-to-back runs will always differ in those
    cells. Excluding them lets us assert true structural equality of scores,
    weights, signals, pillars, regime, and metadata.
    """
    drop = {"timestamp", "computed_at"}
    if isinstance(obj, dict):
        return {k: _strip_timestamps(v) for k, v in obj.items() if k not in drop}
    if isinstance(obj, list):
        return [_strip_timestamps(v) for v in obj]
    return obj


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
    # Deep-structure equality (sans wall-clock timestamps) catches the silent
    # regressions where totals happen to coincide but per-layer or per-signal
    # weights or scores drifted.
    assert _strip_timestamps([layer.model_dump() for layer in dec_a.layers]) == (
        _strip_timestamps([layer.model_dump() for layer in dec_b.layers])
    )


@pytest.mark.asyncio
async def test_layer_weight_override_changes_total_score() -> None:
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

    Production weights (`src/scoring/layer3_timing.py:50-56`) put 0.60 on the
    three implemented signals (support_resistance_distance=0.25,
    rsi_weekly=0.20, realized_vol_regime=0.15) with the remaining 0.40 on
    stubs that score 0. With the fixture's flat 60-point daily series,
    `realized_vol_regime` hits the missing-data branch in
    `src/scoring/layer3_timing.py:296-308` and scores 0 too, so the baseline
    layer score comes almost entirely from `support_resistance_distance`.
    Shifting all weight onto `realized_vol_regime` therefore drives the layer
    toward 0 while the baseline lands above it. The exact numbers don't
    matter for the assertion — we only need the two layer scores to differ.
    """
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
