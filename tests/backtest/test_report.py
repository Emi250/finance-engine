"""Tests for backtest report writers (JSON / YAML / Markdown)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from src.backtest.calibration import EdgeReport, SignalEdge
from src.backtest.report import (
    render_markdown_report,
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


def test_markdown_has_all_eight_sections() -> None:
    report = EdgeReport(
        per_signal={"timing.rsi": SignalEdge(0.07, 0.02, 0.54, 0.015, 0.99, 1200)},
        per_pillar={"smart_money": SignalEdge(0.05, 0.04, 0.52, 0.012, 0.6, 800)},
        per_layer={"macro": SignalEdge(0.04, 0.05, 0.51, 0.010, 1.0, 1200)},
        total_score=SignalEdge(0.10, 0.001, 0.56, 0.022, 1.0, 1200),
        metadata={
            "run_id": "abc",
            "date_from": "2023-01-01",
            "date_to": "2024-12-31",
            "universe": ["MSFT"],
            "weights_version": "live-default",
            "engine_version": "0.1.0",
            "forward_window": 60,
            "n_rows": 1200,
            "suggested_weights": {"macro": 0.3, "selection": 0.5, "timing": 0.2},
        },
    )
    out = render_markdown_report(report)
    for header in [
        "## 1. Run metadata",
        "## 2. Headline",
        "## 3. Layer breakdown",
        "## 4. Pillar table",
        "## 5. Top signals",
        "## 6. Coverage matrix",
        "## 7. Suggested weights",
        "## 8. Known limitations",
    ]:
        assert header in out


def test_markdown_nan_ic_signals_pushed_to_bottom() -> None:
    """Signals with NaN IC must not pollute the Top 3 panel."""
    nan = float("nan")
    report = EdgeReport(
        per_signal={
            "good.signal": SignalEdge(0.10, 0.01, 0.55, 0.02, 1.0, 500),
            "bad.signal": SignalEdge(-0.08, 0.05, 0.45, -0.01, 1.0, 500),
            "stub.signal": SignalEdge(nan, nan, nan, nan, 0.0, 0),
        },
        per_pillar={},
        per_layer={},
        total_score=SignalEdge(0.05, 0.1, 0.52, 0.01, 1.0, 500),
        metadata={"universe": ["MSFT"]},
    )
    out = render_markdown_report(report)
    # Find the Top 3 block.
    top_block_start = out.index("**Top 3 by IC:**")
    bottom_block_start = out.index("**Bottom 3:**")
    top_block = out[top_block_start:bottom_block_start]

    # The first listed top signal must be the good one, not the NaN-stub.
    assert "good.signal" in top_block
    # Top block should list good before bad before stub when there are 3 entries.
    assert top_block.index("good.signal") < top_block.index("bad.signal")
    assert top_block.index("bad.signal") < top_block.index("stub.signal")


def test_markdown_no_suggested_weights_falls_back() -> None:
    report = EdgeReport(
        per_signal={},
        per_pillar={},
        per_layer={},
        total_score=SignalEdge(0.0, 1.0, 0.5, 0.0, 1.0, 0),
        metadata={"universe": []},
    )
    out = render_markdown_report(report)
    assert "_Optimizer not run for this report._" in out


def test_markdown_roundtrips_through_utf8_file(tmp_path: Path) -> None:
    """Markdown report contains em-dash (—) and arrow (→); cp1252 would crash.

    Pins the encoding contract: writers must pass ``encoding="utf-8"`` so
    Windows' default cp1252 codec never sees the non-ASCII glyphs.
    """
    report = EdgeReport(
        per_signal={},
        per_pillar={},
        per_layer={},
        total_score=SignalEdge(0.0, 1.0, 0.5, 0.0, 1.0, 0),
        metadata={
            "date_from": "2023-01-01",
            "date_to": "2024-12-31",
            "universe": ["MSFT"],
        },
    )
    rendered = render_markdown_report(report)
    assert "—" in rendered
    assert "→" in rendered

    path = tmp_path / "report.md"
    path.write_text(rendered, encoding="utf-8")
    read_back = path.read_text(encoding="utf-8")
    assert "—" in read_back
    assert "→" in read_back


def test_markdown_lists_phase5_followups() -> None:
    """Section 8 must surface the snapshot↔engine impedance follow-ups."""
    report = EdgeReport(
        per_signal={},
        per_pillar={},
        per_layer={},
        total_score=SignalEdge(0.0, 1.0, 0.5, 0.0, 1.0, 0),
        metadata={"universe": []},
    )
    out = render_markdown_report(report)
    assert "smart_money.openinsider_cluster" in out
    assert "smart_money.13d_13g" in out
    assert "earnings_momentum.surprise" in out
    assert "sentiment_contrarian.put_call_ratio" in out
    assert "snapshot↔engine impedance" in out
