"""Report writers for the backtest edge-analysis output.

Three outputs:

- ``summary.json`` — machine-readable, full panel of metrics.
- ``weights_suggested.yaml`` — optimizer output (one ``layer_weights`` map).
- ``report.md`` — human-readable, committable, follows SPEC §6.6's
  eight-section schema.

All writers create parent directories as needed and serialize via
:func:`dataclasses.asdict` / :func:`yaml.safe_dump` so NaNs and dates
round-trip to strings cleanly.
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
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def write_weights_suggestion_yaml(suggestion: dict[str, float], path: Path) -> None:
    """Emit a layer-weights suggestion as a YAML file the engine can load.

    Output shape matches what :class:`WeightsConfig` expects under
    ``layer_weights``, so the file is directly usable as a
    ``--weights-override`` input to a follow-up backtest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"layer_weights": suggestion}, sort_keys=True),
        encoding="utf-8",
    )


def render_markdown_report(report: EdgeReport) -> str:
    """Render the 8-section Markdown edge report per SPEC §6.6.

    Sections (in order):
      1. Run metadata
      2. Headline (total_score IC, hit rate, decile lift)
      3. Layer breakdown table
      4. Pillar table
      5. Top signals (top 3 + bottom 3 by IC, NaN-tolerant sort)
      6. Coverage matrix
      7. Suggested weights
      8. Known limitations

    NaN-handling for the top/bottom sort: signals with ``ic = NaN``
    (insufficient samples) are pushed to the bottom by treating them as
    -2 in the sort key (since ``NaN != NaN`` evaluates True). This
    keeps the top-3 panel populated with real, calibrated signals
    even when most pillars degrade to NaN in early runs.
    """
    m = report.metadata
    lines: list[str] = []
    lines.append(f"# Backtest baseline — {m.get('date_from')} → {m.get('date_to')}\n")

    lines.append("## 1. Run metadata\n")
    universe = m.get("universe", [])
    if not isinstance(universe, list):
        universe = []
    lines.append(f"- run_id: `{m.get('run_id')}`")
    lines.append(f"- universe: {', '.join(str(u) for u in universe)}")
    lines.append(f"- weights_version: `{m.get('weights_version')}`")
    lines.append(f"- engine_version: `{m.get('engine_version')}`")
    lines.append(f"- forward_window: {m.get('forward_window')}d  · n_rows: {m.get('n_rows')}\n")

    ts = report.total_score
    lines.append("## 2. Headline\n")
    lines.append(f"- total_score IC: **{ts.ic:.3f}** (p={ts.ic_pvalue:.3g})")
    lines.append(f"- hit rate (sign-match): {ts.hit_rate:.1%}")
    lines.append(f"- decile lift: {ts.decile_lift:+.3f}\n")

    lines.append("## 3. Layer breakdown\n")
    lines.append("| Layer | IC | p-value | hit rate | decile lift | n |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, e in report.per_layer.items():
        lines.append(
            f"| {name} | {e.ic:.3f} | {e.ic_pvalue:.3g} | {e.hit_rate:.1%} "
            f"| {e.decile_lift:+.3f} | {e.n_samples} |"
        )
    lines.append("")

    lines.append("## 4. Pillar table\n")
    lines.append("| Pillar | IC | hit rate | coverage | n |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, e in report.per_pillar.items():
        lines.append(
            f"| {name} | {e.ic:.3f} | {e.hit_rate:.1%} | {e.coverage:.0%} | {e.n_samples} |"
        )
    lines.append("")

    # NaN-tolerant sort: NaN != NaN is True for IEEE-754, so we map NaN -> -2
    # to push insufficient-sample signals to the bottom, keeping the top-3
    # panel populated with real edges.
    sorted_sig = sorted(
        report.per_signal.items(),
        key=lambda kv: kv[1].ic if not (kv[1].ic != kv[1].ic) else -2,  # noqa: SIM202, PLR0124
        reverse=True,
    )
    lines.append("## 5. Top signals\n")
    lines.append("**Top 3 by IC:**")
    for name, e in sorted_sig[:3]:
        lines.append(f"- `{name}` — IC={e.ic:.3f}, hit={e.hit_rate:.1%}, n={e.n_samples}")
    lines.append("\n**Bottom 3:**")
    for name, e in sorted_sig[-3:]:
        lines.append(f"- `{name}` — IC={e.ic:.3f}, hit={e.hit_rate:.1%}, n={e.n_samples}")
    lines.append("")

    lines.append("## 6. Coverage matrix\n")
    lines.append("| Signal | coverage |")
    lines.append("|---|---:|")
    for name, e in report.per_signal.items():
        lines.append(f"| `{name}` | {e.coverage:.0%} |")
    lines.append("")

    lines.append("## 7. Suggested weights\n")
    suggestion = m.get("suggested_weights")
    if isinstance(suggestion, dict) and suggestion:
        for k, v in suggestion.items():
            lines.append(f"- `{k}`: **{float(v):.2f}**")
    else:
        lines.append("_Optimizer not run for this report._")
    lines.append("")

    lines.append("## 8. Known limitations\n")
    # Production stubs (no PIT history / blocked by external source).
    lines.append("- `earnings_momentum.eps_revisions`: stub (no PIT history).")
    lines.append("- `valuation.fwd_pe`: stub (consensus estimates not PIT in free providers).")
    lines.append(
        "- `analyst_filtered`, `13f_top_funds`, `congressional_buys`, `social_zscore`: "
        "stub (production stubs)."
    )
    lines.append("- Calibration sample ≈ 1.3k obs/signal; ridge regularization is mandatory.")
    # Phase 5 follow-ups: snapshot↔engine impedance for L2 signals.
    lines.append(
        "- `smart_money.openinsider_cluster`: replays as empty "
        "(snapshot dict not parsed back to model in `_ReplaySources`)."
    )
    lines.append(
        "- `smart_money.13d_13g`: replays as empty "
        "(snapshot dict not parsed back to model in `_ReplaySources`)."
    )
    lines.append(
        "- `earnings_momentum.surprise`: replays as empty "
        "(snapshot dict not parsed back to model in `_ReplaySources`)."
    )
    lines.append(
        "- `sentiment_contrarian.put_call_ratio`, `sentiment_contrarian.google_trends`: "
        "replay as empty (snapshot dict not parsed back to model in `_ReplaySources`)."
    )
    lines.append(
        "- Backtest currently calibrates Layer 1 + Layer 3 with high fidelity; Layer 2 "
        "selection scores are present but most pillars degrade to neutral due to "
        "snapshot↔engine impedance. See follow-up backlog."
    )
    return "\n".join(lines) + "\n"
