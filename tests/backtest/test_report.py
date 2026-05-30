"""Tests for backtest report writers (JSON / YAML / Markdown)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from src.backtest.calibration import EdgeReport, SignalEdge
from src.backtest.report import (
    write_summary_json,
    write_weights_suggestion_yaml,
)


def test_summary_json_has_required_keys(tmp_path: Path) -> None:
    report = EdgeReport(
        per_signal={
            "macro.yield_curve": SignalEdge(
                ic=0.08,
                ic_pvalue=0.01,
                hit_rate=0.55,
                decile_lift=0.02,
                coverage=0.95,
                n_samples=100,
            )
        },
        per_pillar={},
        per_layer={},
        total_score=SignalEdge(
            ic=0.12,
            ic_pvalue=0.001,
            hit_rate=0.58,
            decile_lift=0.03,
            coverage=1.0,
            n_samples=100,
        ),
        metadata={"forward_window": 60, "n_rows": 100},
    )
    path = tmp_path / "summary.json"
    write_summary_json(report, path)

    data = json.loads(path.read_text())
    assert data["per_signal"]["macro.yield_curve"]["ic"] == pytest.approx(0.08)
    assert data["total_score"]["ic"] == pytest.approx(0.12)
    assert data["metadata"]["forward_window"] == 60


def test_summary_json_creates_parent_dirs(tmp_path: Path) -> None:
    report = EdgeReport(
        per_signal={},
        per_pillar={},
        per_layer={},
        total_score=SignalEdge(
            ic=0.0, ic_pvalue=1.0, hit_rate=0.5, decile_lift=0.0, coverage=1.0, n_samples=0
        ),
        metadata={},
    )
    nested = tmp_path / "a" / "b" / "summary.json"
    write_summary_json(report, nested)
    assert nested.exists()


def test_weights_suggestion_yaml_roundtrip(tmp_path: Path) -> None:
    suggestion = {"macro": 0.30, "selection": 0.50, "timing": 0.20}
    path = tmp_path / "weights_suggested.yaml"
    write_weights_suggestion_yaml(suggestion, path)

    loaded = yaml.safe_load(path.read_text())
    assert loaded == {"layer_weights": suggestion}
