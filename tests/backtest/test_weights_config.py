"""Validation tests for `WeightsConfig`.

The override model is the only seam between operator-supplied YAML and the
deterministic scoring engine — bad inputs must be rejected loudly here so the
layer aggregators can stay focused on math, not defensive lookups.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from src.backtest.weights_config import WeightsConfig


def test_valid_layer_weights_passes() -> None:
    cfg = WeightsConfig(layer_weights={"macro": 0.3, "selection": 0.5, "timing": 0.2})
    assert cfg.layer_weights == {"macro": 0.3, "selection": 0.5, "timing": 0.2}


def test_all_none_passes() -> None:
    # The "passthrough" config (every field None) must remain valid; it is
    # how callers ask for production defaults explicitly.
    cfg = WeightsConfig()
    assert cfg.layer_weights is None


def test_negative_weight_rejected() -> None:
    with pytest.raises(ValidationError, match="negative weight"):
        WeightsConfig(layer_weights={"macro": -0.1, "selection": 0.6, "timing": 0.5})


def test_negative_weight_in_layer3_rejected() -> None:
    with pytest.raises(ValidationError, match="negative weight"):
        WeightsConfig(
            layer3_signal_weights={
                "support_resistance_distance": 1.1,
                "volume_profile": 0.0,
                "options_skew": 0.0,
                "rsi_weekly": -0.1,
                "realized_vol_regime": 0.0,
            }
        )


def test_negative_weight_in_nested_layer2_rejected() -> None:
    with pytest.raises(ValidationError, match="negative weight"):
        WeightsConfig(layer2_signal_weights={"fundamentals": {"a": -0.5, "b": 1.5}})


def test_empty_dict_rejected_layer_weights() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        WeightsConfig(layer_weights={})


def test_empty_dict_rejected_layer1() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        WeightsConfig(layer1_signal_weights={})


def test_empty_outer_layer2_dict_rejected() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        WeightsConfig(layer2_signal_weights={})


def test_empty_inner_layer2_dict_rejected() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        WeightsConfig(layer2_signal_weights={"fundamentals": {}})


def test_unknown_layer_key_rejected() -> None:
    with pytest.raises(ValidationError, match="layer_weights must use exactly"):
        WeightsConfig(layer_weights={"macro": 0.3, "selection": 0.5, "timing": 0.1, "extra": 0.1})


def test_missing_layer_key_rejected() -> None:
    with pytest.raises(ValidationError, match="layer_weights must use exactly"):
        WeightsConfig(layer_weights={"macro": 0.5, "selection": 0.5})


def test_sum_not_one_rejected() -> None:
    with pytest.raises(ValidationError, match="must sum to 1.0"):
        WeightsConfig(layer_weights={"macro": 0.1, "selection": 0.1, "timing": 0.1})


def test_signal_weight_sum_not_one_rejected() -> None:
    with pytest.raises(ValidationError, match="must sum to 1.0"):
        WeightsConfig(layer3_signal_weights={"support_resistance_distance": 0.5})
