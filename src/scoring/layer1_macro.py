"""Layer 1 — Macro scorer.

Implements SPEC.md §5 exactly:

| Signal               | Weight | Source              | Input unit          |
|----------------------|--------|---------------------|---------------------|
| yield_curve_2s10s    | 0.20   | fred:T10Y2Y         | basis points (bp)   |
| hy_spreads           | 0.20   | fred:BAMLH0A0HYM2   | basis points (bp)   |
| nfci                 | 0.20   | fred:NFCI           | index z-score-ish   |
| ism_pmi              | 0.15   | fmp:ISM             | index, 50 neutral   |
| vix                  | 0.15   | yfinance:^VIX       | points              |
| dxy_trend            | 0.10   | yfinance:DX-Y.NYB   | pct vs SMA200       |

The threshold tables come straight from SPEC §5 — each raw value maps to a
discrete score in {-2, -1, 0, +1, +2}. The layer score is a weighted average,
then classified into one of 5 regimes:

| Regime           | Score range  | Portfolio band |
|------------------|--------------|----------------|
| risk_on_strong   | [1.0, +∞)    | 80-100%        |
| risk_on          | [0.3, 1.0)   | 60-80%         |
| neutral          | [-0.3, 0.3)  | 40-60%         |
| defensive        | [-1.0, -0.3) | 20-40%         |
| risk_off         | (-∞, -1.0)   | 0-20%          |

**Missing signals**: if a value is `None` or absent, it's excluded and the
remaining weights are re-normalized so they sum to 1.0. This keeps Layer 1
useful when (a) ISM PMI lacks a source until FMP lands, or (b) a feed
transiently fails. The set of missing signals is logged via `structlog`.

**Unit conventions**: callers must convert before invoking. FRED returns
T10Y2Y / BAMLH0A0HYM2 in pct points (e.g. 0.50); multiply by 100 to get bp.
DXY trend is `(price/sma200 - 1) * 100` in pct.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import structlog

from src.scoring.base import LayerScore, PillarScore, Signal

if TYPE_CHECKING:
    from src.backtest.weights_config import WeightsConfig

logger = structlog.get_logger(__name__)


# ===== Per-signal threshold functions (SPEC §5) =====


def _yield_curve_2s10s_score(bp: float) -> int:
    """T10Y2Y in basis points. Steeper = more risk-on."""
    if bp > 100:
        return 2
    if bp > 50:
        return 1
    if bp > 0:
        return 0
    if bp > -50:
        return -1
    return -2


def _hy_spreads_score(bp: float) -> int:
    """ICE BofA HY OAS in basis points. Tighter = more risk-on."""
    if bp < 350:
        return 2
    if bp < 450:
        return 1
    if bp < 550:
        return 0
    if bp < 650:
        return -1
    return -2


def _nfci_score(x: float) -> int:
    """Chicago Fed NFCI. More negative = looser conditions = risk-on."""
    if x < -0.5:
        return 2
    if x < 0:
        return 1
    if x < 0.25:
        return 0
    if x < 0.5:
        return -1
    return -2


def _ism_pmi_score(x: float) -> int:
    """ISM Manufacturing PMI. >50 = expansion."""
    if x > 55:
        return 2
    if x > 50:
        return 1
    if x >= 48:
        return 0
    if x >= 45:
        return -1
    return -2


def _vix_score(x: float) -> int:
    """CBOE VIX. Lower = complacent = risk-on (modulo tail risk)."""
    if x < 15:
        return 2
    if x < 20:
        return 1
    if x < 25:
        return 0
    if x < 30:
        return -1
    return -2


def _dxy_trend_score(pct: float) -> int:
    """DXY % deviation from SMA200. Strong dollar = headwind for equities."""
    if pct < -5:
        return 2
    if pct < -1:
        return 1
    if pct < 1:
        return 0
    if pct < 5:
        return -1
    return -2


# ===== Signal configuration =====


@dataclass(frozen=True)
class SignalConfig:
    name: str
    weight: float
    source: str
    score_fn: Callable[[float], int]
    unit: str


LAYER1_SIGNALS: dict[str, SignalConfig] = {
    "yield_curve_2s10s": SignalConfig(
        name="yield_curve_2s10s",
        weight=0.20,
        source="fred:T10Y2Y",
        score_fn=_yield_curve_2s10s_score,
        unit="basis_points",
    ),
    "hy_spreads": SignalConfig(
        name="hy_spreads",
        weight=0.20,
        source="fred:BAMLH0A0HYM2",
        score_fn=_hy_spreads_score,
        unit="basis_points",
    ),
    "nfci": SignalConfig(
        name="nfci",
        weight=0.20,
        source="fred:NFCI",
        score_fn=_nfci_score,
        unit="index",
    ),
    "ism_pmi": SignalConfig(
        name="ism_pmi",
        weight=0.15,
        source="fmp:ISM",
        score_fn=_ism_pmi_score,
        unit="index_50_neutral",
    ),
    "vix": SignalConfig(
        name="vix",
        weight=0.15,
        source="yfinance:^VIX",
        score_fn=_vix_score,
        unit="points",
    ),
    "dxy_trend": SignalConfig(
        name="dxy_trend",
        weight=0.10,
        source="yfinance:DX-Y.NYB",
        score_fn=_dxy_trend_score,
        unit="pct_vs_sma200",
    ),
}


assert sum(s.weight for s in LAYER1_SIGNALS.values()) == 1.0, "Layer 1 weights must sum to 1.0"

# Layer 1 contributes 30% to the total Decision score per SPEC §8.
LAYER1_TOTAL_WEIGHT: float = 0.30


# ===== Regime classification (SPEC §5) =====


@dataclass(frozen=True)
class Regime:
    name: str
    score_low: float  # inclusive
    score_high: float  # exclusive
    portfolio_band: str  # e.g. "80-100%"


REGIMES: tuple[Regime, ...] = (
    Regime("risk_on_strong", 1.0, 10.0, "80-100%"),
    Regime("risk_on", 0.3, 1.0, "60-80%"),
    Regime("neutral", -0.3, 0.3, "40-60%"),
    Regime("defensive", -1.0, -0.3, "20-40%"),
    Regime("risk_off", -10.0, -1.0, "0-20%"),
)


def classify_regime(score: float) -> str:
    """Map a Layer 1 weighted score to its regime name (SPEC §5)."""
    for r in REGIMES:
        if r.score_low <= score < r.score_high:
            return r.name
    # Out-of-bounds (only possible if score ≥ 10 or ≤ -10, which can't happen
    # given Signal score ∈ [-2,2]) — pick the extreme.
    return "risk_on_strong" if score >= 1.0 else "risk_off"


def position_size_band(regime: str) -> str:
    """Return the portfolio-level equity allocation band for a regime."""
    for r in REGIMES:
        if r.name == regime:
            return r.portfolio_band
    raise ValueError(f"unknown regime: {regime}")


# ===== Scoring entry points =====


def score_signal(
    name: str,
    raw_value: float,
    timestamp: datetime,
    extra_metadata: dict[str, object] | None = None,
) -> Signal:
    """Apply SPEC §5 thresholds to one signal. Returns a `Signal` ready to aggregate."""
    if name not in LAYER1_SIGNALS:
        raise ValueError(f"unknown Layer 1 signal: {name}")
    cfg = LAYER1_SIGNALS[name]
    score = float(cfg.score_fn(raw_value))
    metadata: dict[str, object] = {"unit": cfg.unit}
    if extra_metadata:
        metadata.update(extra_metadata)
    return Signal(
        name=name,
        value=raw_value,
        score=score,
        weight=cfg.weight,
        source=cfg.source,
        timestamp=timestamp,
        metadata=metadata,
    )


def compute_layer1(
    raw_values: dict[str, float | None],
    computed_at: datetime,
    weights_override: WeightsConfig | None = None,
) -> LayerScore:
    """Compute Layer 1 macro `LayerScore` from raw indicator values.

    `raw_values`: dict keyed by signal name (e.g. "yield_curve_2s10s"). Values
    in the unit declared by `LAYER1_SIGNALS[name].unit`. `None` or absent keys
    are treated as missing — their weights drop out and the remaining ones are
    re-normalized to sum to 1.0.

    `weights_override.layer1_signal_weights`, when supplied, replaces the
    production per-signal weights for the missing-signal renormalization.

    Raises `ValueError` if no signals are present.
    """
    sig_weights: dict[str, float] = (
        weights_override.layer1_signal_weights
        if weights_override is not None and weights_override.layer1_signal_weights is not None
        else {name: cfg.weight for name, cfg in LAYER1_SIGNALS.items()}
    )

    present: list[Signal] = []
    missing: list[str] = []

    for sig_name in LAYER1_SIGNALS:
        raw = raw_values.get(sig_name)
        if raw is None:
            missing.append(sig_name)
            continue
        sig = score_signal(sig_name, raw, computed_at)
        # Override per-signal weight on the Signal object so downstream
        # consumers (and the renormalization below) see the overridden value.
        if sig_name in sig_weights and sig.weight != sig_weights[sig_name]:
            sig = sig.model_copy(update={"weight": sig_weights[sig_name]})
        present.append(sig)

    if not present:
        raise ValueError("Layer 1 needs at least one present signal")

    if missing:
        logger.warning(
            "layer1_missing_signals",
            missing=missing,
            present=[s.name for s in present],
        )

    total_weight = sum(s.weight for s in present)
    weighted_score = sum(s.score * (s.weight / total_weight) for s in present)
    # Clamp tiny float overflows so Pydantic's ge=-2, le=2 doesn't trip.
    weighted_score = max(-2.0, min(2.0, weighted_score))

    pillar = PillarScore(
        pillar="macro",
        score=weighted_score,
        weight=1.0,
        signals=present,
    )

    return LayerScore(
        layer="macro",
        score=weighted_score,
        weight=LAYER1_TOTAL_WEIGHT,
        pillars=[pillar],
        regime=classify_regime(weighted_score),
        computed_at=computed_at,
    )


__all__ = [
    "LAYER1_SIGNALS",
    "LAYER1_TOTAL_WEIGHT",
    "REGIMES",
    "Regime",
    "SignalConfig",
    "classify_regime",
    "compute_layer1",
    "position_size_band",
    "score_signal",
]
