"""Optional per-run weight overrides for the deterministic engine.

Default behavior (`weights_override=None`) is byte-identical to the
production engine. A non-None override flows down to the layer aggregators
and replaces the module-level constants for that single call.

Fields are all optional — passing `WeightsConfig(layer_weights={...})`
only overrides layer-level weights; the per-signal and per-pillar weights
keep their production defaults. Any non-None mapping must sum to 1.0
(within 1e-4).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Self

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, model_validator

#: Canonical layer names. `layer_weights` must use exactly this key set —
#: extras or missing keys break the layer aggregator (KeyError or silent zero
#: depending on the call site).
ALLOWED_LAYER_KEYS: frozenset[str] = frozenset({"macro", "selection", "timing"})


def _validate_weight_dict(name: str, weights: dict[str, float]) -> None:
    """Shared rules for any weight dict: non-empty, non-negative, sums to 1.0."""
    if not weights:
        raise ValueError(f"{name} must not be empty (use None to keep production defaults)")
    negatives = {k: v for k, v in weights.items() if v < 0.0}
    if negatives:
        raise ValueError(f"{name} has negative weight(s): {negatives}")
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"{name} must sum to 1.0 (got {total})")


class WeightsConfig(BaseModel):
    """Optional overrides. Any field left None falls back to production defaults."""

    layer_weights: dict[str, float] | None = None
    layer1_signal_weights: dict[str, float] | None = None
    layer2_pillar_weights: dict[str, float] | None = None
    layer2_signal_weights: dict[str, dict[str, float]] | None = None
    layer3_signal_weights: dict[str, float] | None = None

    @model_validator(mode="after")
    def _validate_weights(self) -> Self:
        for name, weights in (
            ("layer_weights", self.layer_weights),
            ("layer1_signal_weights", self.layer1_signal_weights),
            ("layer2_pillar_weights", self.layer2_pillar_weights),
            ("layer3_signal_weights", self.layer3_signal_weights),
        ):
            if weights is not None:
                _validate_weight_dict(name, weights)

        if self.layer_weights is not None:
            extra = set(self.layer_weights) - ALLOWED_LAYER_KEYS
            missing = ALLOWED_LAYER_KEYS - set(self.layer_weights)
            if extra or missing:
                raise ValueError(
                    f"layer_weights must use exactly {sorted(ALLOWED_LAYER_KEYS)}"
                    f" (extra={sorted(extra)}, missing={sorted(missing)})"
                )

        if self.layer2_signal_weights is not None:
            if not self.layer2_signal_weights:
                raise ValueError(
                    "layer2_signal_weights must not be empty (use None to keep production defaults)"
                )
            for pillar, group in self.layer2_signal_weights.items():
                _validate_weight_dict(f"layer2_signal_weights[{pillar}]", group)
        return self

    def stable_hash(self) -> str:
        """Stable 12-char hash for the `weights_version` column."""
        canonical = json.dumps(self.model_dump(), sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_weights_config(path: str | Path) -> WeightsConfig:
    """Load a YAML file into a validated `WeightsConfig`."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return WeightsConfig.model_validate(raw)


DEFAULT_WEIGHTS_VERSION: str = "live-default"
"""Sentinel used in BacktestRun.weights_version when no override was supplied."""


__all__ = [
    "DEFAULT_WEIGHTS_VERSION",
    "WeightsConfig",
    "load_weights_config",
]
