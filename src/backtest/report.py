"""Report writers for the backtest edge-analysis output.

Two outputs at this layer:

- ``summary.json`` — machine-readable, full panel of metrics.
- ``weights_suggested.yaml`` — optimizer output (one ``layer_weights`` map).

The human-readable Markdown renderer lives in the same module and is
added in the next task (Phase 9.2). All writers create parent
directories as needed and serialize via :func:`dataclasses.asdict` /
:func:`yaml.safe_dump` so NaNs and dates round-trip to strings cleanly.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from src.backtest.calibration import EdgeReport


def write_summary_json(report: EdgeReport, path: Path) -> None:
    """Serialize an :class:`EdgeReport` to a JSON file.

    Per-signal / per-pillar / per-layer panels are emitted as ``{name:
    SignalEdge}`` maps via :func:`dataclasses.asdict`. ``metadata`` is
    copied verbatim with ``default=str`` so dates, UUIDs, and any
    nested objects coerce to strings cleanly.
    """
    payload = {
        "per_signal": {k: asdict(v) for k, v in report.per_signal.items()},
        "per_pillar": {k: asdict(v) for k, v in report.per_pillar.items()},
        "per_layer": {k: asdict(v) for k, v in report.per_layer.items()},
        "total_score": asdict(report.total_score),
        "metadata": dict(report.metadata),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def write_weights_suggestion_yaml(suggestion: dict[str, float], path: Path) -> None:
    """Emit a layer-weights suggestion as a YAML file the engine can load.

    Output shape matches what :class:`WeightsConfig` expects under
    ``layer_weights``, so the file is directly usable as a
    ``--weights-override`` input to a follow-up backtest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"layer_weights": suggestion}, sort_keys=True))
