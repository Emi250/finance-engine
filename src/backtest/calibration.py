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
from datetime import date
from itertools import product
from typing import TYPE_CHECKING, Any
from uuid import UUID

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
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


def _build_edge_report(
    rows: list[Any],
    *,
    metadata: dict[str, object],
) -> EdgeReport:
    """Compute the full EdgeReport panel from a list of joined rows.

    ``rows`` is a list of ``(BacktestDecisionRow, BacktestSnapshotRow,
    BacktestOutcomeRow)`` tuples (or row objects supporting the same
    tuple unpacking).
    """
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

    md = dict(metadata)
    md.setdefault("n_rows", n_rows)
    return EdgeReport(
        per_signal=per_signal,
        per_pillar=per_pillar,
        per_layer=per_layer,
        total_score=total_edge,
        metadata=md,
    )


async def _fetch_joined_rows(
    run_id: UUID,
    *,
    db: AsyncSession,
    forward_window: int,
) -> list[Any]:
    from src.db.models import (
        BacktestDecisionRow,
        BacktestOutcomeRow,
        BacktestSnapshotRow,
    )

    return list(
        (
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
    )


async def analyze_run(
    run_id: UUID,
    *,
    db: AsyncSession,
    forward_window: int = 60,
    train_test_split: bool = False,
    train_frac: float = 0.7,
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

    When ``train_test_split=True``, two additional reports built from
    temporal-split slices (by ``as_of_date``) are attached to the returned
    report's metadata under ``"train_report"`` and ``"test_report"``.
    """
    rows = await _fetch_joined_rows(run_id, db=db, forward_window=forward_window)

    metadata: dict[str, object] = {
        "run_id": str(run_id),
        "forward_window": forward_window,
        "n_rows": len(rows),
    }

    if not train_test_split or not rows:
        return _build_edge_report(rows, metadata=metadata)

    # Temporal split by as_of_date — the same date lands entirely on one side.
    as_of_dates = sorted({row[0].as_of_date for row in rows})
    train_dates, test_dates = temporal_split(as_of_dates, train_frac=train_frac)
    train_set = set(train_dates)
    test_set = set(test_dates)

    train_rows = [r for r in rows if r[0].as_of_date in train_set]
    test_rows = [r for r in rows if r[0].as_of_date in test_set]

    train_report = _build_edge_report(
        train_rows,
        metadata={
            "run_id": str(run_id),
            "forward_window": forward_window,
            "split": "train",
            "n_rows": len(train_rows),
        },
    )
    test_report = _build_edge_report(
        test_rows,
        metadata={
            "run_id": str(run_id),
            "forward_window": forward_window,
            "split": "test",
            "n_rows": len(test_rows),
        },
    )
    metadata["train_report"] = train_report
    metadata["test_report"] = test_report
    metadata["train_frac"] = train_frac

    return _build_edge_report(rows, metadata=metadata)


# ----- Task 7.4: temporal split + stability -----


def temporal_split(dates: list[date], train_frac: float = 0.7) -> tuple[list[date], list[date]]:
    """Sort ``dates`` ascending and split into (train, test) by ``train_frac``.

    ``train_frac=0.7`` puts the first 70% (rounded down) of unique sorted
    dates in train, the remainder in test. Preserves duplicates within
    each side.
    """
    sorted_d = sorted(dates)
    n_train = int(len(sorted_d) * train_frac)
    return sorted_d[:n_train], sorted_d[n_train:]


def is_unstable(ic_series: list[float], ratio_threshold: float = 1.5) -> bool:
    """Flag a signal as unstable if ``std / |mean| > ratio_threshold``.

    Empty / all-NaN series → unstable (True).
    Mean of zero → unstable (True) — the ratio is undefined and an IC
    that averages exactly zero across windows has no usable edge.
    """
    arr = np.array([x for x in ic_series if not np.isnan(x)], dtype=float)
    if arr.size < 1:
        return True
    mean = float(arr.mean())
    if mean == 0.0:
        return True
    return float(arr.std() / abs(mean)) > ratio_threshold


# ----- Phase 8: weight optimizers -----


def suggest_weights_grid(
    scores: pl.DataFrame,
    forward: np.ndarray,
    bands: dict[str, tuple[float, float]],
    step: float = 0.05,
) -> dict[str, float]:
    """Constrained grid search over per-layer weights, maximizing IC.

    For each key ``k`` in ``bands``, enumerates weights on
    ``np.arange(lo, hi+step, step)``. Only combinations whose weights
    sum to 1.0 (within 1e-6) are evaluated. The combined score is
    computed as ``sum(scores[f"{k}_score"] * w)`` and ranked by
    Spearman IC against ``forward``. Returns the combo with highest IC.

    Returns a dict mapping each key to its chosen weight. When no valid
    combination yields a finite IC, falls back to a uniform allocation.
    """
    keys = list(bands.keys())
    if not keys:
        return {}

    grids = [np.arange(lo, hi + step, step) for lo, hi in bands.values()]
    score_arrays = [scores[f"{k}_score"].to_numpy().astype(float) for k in keys]

    best_ic = -np.inf
    best_combo: tuple[float, ...] | None = None

    for combo in product(*grids):
        if abs(sum(combo) - 1.0) > 1e-6:
            continue
        total = np.zeros_like(forward, dtype=float)
        for arr, w in zip(score_arrays, combo, strict=True):
            total = total + arr * float(w)
        ic, _ = information_coefficient(total, forward)
        if np.isnan(ic):
            continue
        if ic > best_ic:
            best_ic = ic
            best_combo = combo

    if best_combo is None:
        n = len(keys)
        return dict.fromkeys(keys, 1.0 / n)

    return {k: float(w) for k, w in zip(keys, best_combo, strict=True)}


def suggest_weights_ridge(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    alpha: float = 1.0,
) -> dict[str, float]:
    """Ridge-regression weight suggestion with non-negativity + normalization.

    Fits ``Ridge(alpha=alpha, positive=True, fit_intercept=False)`` on
    ``(X, y)``. Coefficients are clamped at 0 and normalized to sum to
    1.0. When all clamped coefficients are zero, returns a uniform
    fallback.
    """
    model = Ridge(alpha=alpha, positive=True, fit_intercept=False, solver="lbfgs")
    model.fit(X, y)
    coefs = np.maximum(np.asarray(model.coef_, dtype=float), 0.0)
    total = float(coefs.sum())
    n = len(names)
    if total == 0.0:
        return dict.fromkeys(names, 1.0 / n)
    normalized = coefs / total
    return {name: float(w) for name, w in zip(names, normalized, strict=True)}
