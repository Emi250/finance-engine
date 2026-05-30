"""Edge-analysis primitives for backtest runs.

Pure-function metrics (Information Coefficient, hit-rate-by-sign, decile
lift) plus an async ``analyze_run`` that joins backtest decisions and
outcomes from the database and emits a structured ``EdgeReport`` with
per-signal, per-pillar, per-layer, and total-score panels.

NaNs are dropped pairwise. Functions with fewer than ``MIN_SAMPLES``
valid observations return NaN — never zero, never an exception — so
callers can render incomplete panels gracefully.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID

import numpy as np
from scipy.stats import spearmanr
from sqlalchemy import select

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

MIN_SAMPLES_IC: int = 30
MIN_SAMPLES_DECILE: int = 50


def information_coefficient(signal: np.ndarray, forward: np.ndarray) -> tuple[float, float]:
    """Spearman rank correlation between ``signal`` and ``forward``.

    Drops NaN pairs. Returns ``(nan, nan)`` if fewer than
    ``MIN_SAMPLES_IC`` valid pairs survive.
    """
    mask = ~(np.isnan(signal) | np.isnan(forward))
    s, f = signal[mask], forward[mask]
    if s.size < MIN_SAMPLES_IC:
        return float("nan"), float("nan")
    result = spearmanr(s, f)
    return float(result.statistic), float(result.pvalue)


def hit_rate_by_sign(signal: np.ndarray, excess_return: np.ndarray) -> float:
    """Fraction of obs where ``sign(signal) == sign(excess_return)``.

    Drops NaN pairs. Returns NaN when no valid pairs survive.
    """
    mask = ~(np.isnan(signal) | np.isnan(excess_return))
    s, e = signal[mask], excess_return[mask]
    if s.size == 0:
        return float("nan")
    return float(np.mean(np.sign(s) == np.sign(e)))


def decile_lift(signal: np.ndarray, forward: np.ndarray) -> float:
    """Mean forward return of the top signal decile minus the bottom decile.

    Returns NaN if fewer than ``MIN_SAMPLES_DECILE`` valid pairs survive
    (deciles would have <5 obs each and be meaningless).
    """
    mask = ~(np.isnan(signal) | np.isnan(forward))
    s, f = signal[mask], forward[mask]
    if s.size < MIN_SAMPLES_DECILE:
        return float("nan")
    order = np.argsort(s)
    n = s.size
    k = max(1, n // 10)
    top = f[order[-k:]]
    bot = f[order[:k]]
    return float(top.mean() - bot.mean())


# ----- Edge report dataclasses -----


@dataclass(frozen=True)
class SignalEdge:
    """One row of edge metrics for a signal / pillar / layer / total."""

    ic: float
    ic_pvalue: float
    hit_rate: float
    decile_lift: float
    coverage: float
    n_samples: int


_NAN_EDGE = SignalEdge(
    ic=float("nan"),
    ic_pvalue=float("nan"),
    hit_rate=float("nan"),
    decile_lift=float("nan"),
    coverage=0.0,
    n_samples=0,
)


@dataclass(frozen=True)
class EdgeReport:
    """Structured edge panel for one backtest run + forward window."""

    per_signal: dict[str, SignalEdge]
    per_pillar: dict[str, SignalEdge]
    per_layer: dict[str, SignalEdge]
    total_score: SignalEdge
    metadata: dict[str, object] = field(default_factory=dict)


# ----- analyze_run -----


def _excess_return(ticker_return: Any, spy_return: Any) -> float | None:
    """Compute alpha = ticker_return - spy_return; returns None if either missing."""
    if ticker_return is None or spy_return is None:
        return None
    try:
        return float(ticker_return) - float(spy_return)
    except (TypeError, ValueError):
        return None


def _edge_from_arrays(
    signals: list[float],
    forwards: list[float],
    *,
    coverage: float,
) -> SignalEdge:
    """Compute the four metrics + coverage from two parallel float lists."""
    s_arr = np.asarray(signals, dtype=float)
    f_arr = np.asarray(forwards, dtype=float)
    ic, p = information_coefficient(s_arr, f_arr)
    return SignalEdge(
        ic=ic,
        ic_pvalue=p,
        hit_rate=hit_rate_by_sign(s_arr, f_arr),
        decile_lift=decile_lift(s_arr, f_arr),
        coverage=coverage,
        n_samples=int(s_arr.size),
    )


def _is_stub_or_missing(status: Any) -> bool:
    return isinstance(status, str) and status in {"stub", "missing"}


async def analyze_run(
    run_id: UUID,
    *,
    db: AsyncSession,
    forward_window: int = 60,
) -> EdgeReport:
    """Join backtest decisions ⨝ outcomes(window=forward_window) and build EdgeReport.

    Per-signal: pulled from ``BacktestSnapshotRow.decision_input``; coverage
      counts rows where ``data_quality[signal]`` is neither ``stub`` nor
      ``missing`` AND the value is numeric.
    Per-pillar: pulled from ``BacktestDecisionRow.pillars`` (a dict
      ``{layer_name: [{pillar, score, metadata}, ...]}``); coverage counts
      rows where the pillar appears with ``metadata.status != "stub"``.
    Per-layer: ``dec.layer1_score / layer2_score / layer3_score`` —
      always present (coverage 1.0).
    Total: ``dec.total_score`` — always present (coverage 1.0).

    Forward return for IC is alpha (``ticker_return - spy_return``).
    Gracefully returns ``SignalEdge(nan, ...)`` when samples are sparse —
    callers can render incomplete panels.
    """
    from src.db.models import (
        BacktestDecisionRow,
        BacktestOutcomeRow,
        BacktestSnapshotRow,
    )

    rows = (
        await db.execute(
            select(BacktestDecisionRow, BacktestSnapshotRow, BacktestOutcomeRow)
            .join(
                BacktestSnapshotRow,
                BacktestDecisionRow.snapshot_id == BacktestSnapshotRow.id,
            )
            .join(
                BacktestOutcomeRow,
                BacktestOutcomeRow.decision_id == BacktestDecisionRow.id,
            )
            .where(
                BacktestDecisionRow.run_id == run_id,
                BacktestOutcomeRow.window_days == forward_window,
            )
        )
    ).all()

    n_rows = len(rows)

    # ----- per_signal -----
    per_signal: dict[str, SignalEdge] = {}
    signal_names: set[str] = set()
    for _dec, snap, _out in rows:
        signal_names.update(snap.decision_input.keys())

    for sig_name in signal_names:
        sigs: list[float] = []
        fwds: list[float] = []
        n_valid = 0
        for _dec, snap, out in rows:
            v = snap.decision_input.get(sig_name)
            q = snap.data_quality.get(sig_name, "ok")
            if _is_stub_or_missing(q) or not isinstance(v, int | float) or isinstance(v, bool):
                continue
            n_valid += 1
            alpha = _excess_return(out.ticker_return, out.spy_return)
            if alpha is None:
                continue
            sigs.append(float(v))
            fwds.append(alpha)
        coverage = (n_valid / n_rows) if n_rows else 0.0
        per_signal[sig_name] = _edge_from_arrays(sigs, fwds, coverage=coverage)

    # ----- per_pillar -----
    per_pillar: dict[str, SignalEdge] = {}
    pillar_names: set[str] = set()
    for dec, _snap, _out in rows:
        pillars_payload = dec.pillars or {}
        for _layer_name, pillar_list in pillars_payload.items():
            if not isinstance(pillar_list, list):
                continue
            for p in pillar_list:
                if isinstance(p, dict) and "pillar" in p:
                    pillar_names.add(str(p["pillar"]))

    for pillar_name in pillar_names:
        sigs_p: list[float] = []
        fwds_p: list[float] = []
        n_present = 0
        for dec, _snap, out in rows:
            score: float | None = None
            status: str = "stub"
            pillars_payload = dec.pillars or {}
            for _layer_name, pillar_list in pillars_payload.items():
                if not isinstance(pillar_list, list):
                    continue
                for p in pillar_list:
                    if not isinstance(p, dict):
                        continue
                    if p.get("pillar") == pillar_name:
                        raw_score = p.get("score")
                        if isinstance(raw_score, int | float) and not isinstance(raw_score, bool):
                            score = float(raw_score)
                        meta = p.get("metadata") or {}
                        status = str(meta.get("status", "ok")) if isinstance(meta, dict) else "ok"
                        break
                if score is not None:
                    break
            if score is None or status == "stub":
                continue
            n_present += 1
            alpha = _excess_return(out.ticker_return, out.spy_return)
            if alpha is None:
                continue
            sigs_p.append(score)
            fwds_p.append(alpha)
        coverage = (n_present / n_rows) if n_rows else 0.0
        per_pillar[pillar_name] = _edge_from_arrays(sigs_p, fwds_p, coverage=coverage)

    # ----- per_layer -----
    per_layer: dict[str, SignalEdge] = {}
    for layer_name, attr in (
        ("macro", "layer1_score"),
        ("selection", "layer2_score"),
        ("timing", "layer3_score"),
    ):
        sigs_l: list[float] = []
        fwds_l: list[float] = []
        for dec, _snap, out in rows:
            raw = getattr(dec, attr)
            if raw is None:
                continue
            alpha = _excess_return(out.ticker_return, out.spy_return)
            if alpha is None:
                continue
            sigs_l.append(float(raw))
            fwds_l.append(alpha)
        per_layer[layer_name] = _edge_from_arrays(sigs_l, fwds_l, coverage=1.0)

    # ----- total -----
    sigs_t: list[float] = []
    fwds_t: list[float] = []
    for dec, _snap, out in rows:
        if dec.total_score is None:
            continue
        alpha = _excess_return(out.ticker_return, out.spy_return)
        if alpha is None:
            continue
        sigs_t.append(float(dec.total_score))
        fwds_t.append(alpha)
    total_edge = _edge_from_arrays(sigs_t, fwds_t, coverage=1.0)
    if n_rows == 0:
        total_edge = _NAN_EDGE

    return EdgeReport(
        per_signal=per_signal,
        per_pillar=per_pillar,
        per_layer=per_layer,
        total_score=total_edge,
        metadata={
            "run_id": str(run_id),
            "forward_window": forward_window,
            "n_rows": n_rows,
        },
    )
