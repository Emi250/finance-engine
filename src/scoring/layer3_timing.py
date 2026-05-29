"""Layer 3 — Timing scorer (SPEC §7).

Layer 3 carries 20% of the final decision score and answers "is now a good
entry / exit moment, given the macro + selection signals are already
favorable?". Per SPEC §7, the layer has 5 signals:

| Signal                       | Weight | Status                              |
|------------------------------|--------|-------------------------------------|
| support_resistance_distance  | 0.25   | **Implemented** (daily SMA proxy)   |
| volume_profile               | 0.20   | Stub — accumulation/distribution    |
| options_skew                 | 0.20   | Stub — options chain parsing        |
| rsi_weekly                   | 0.20   | **Implemented** (RSI-14 on weekly)  |
| realized_vol_regime          | 0.15   | **Implemented** (annualized rolling)|

Modeled as a single pillar `timing` holding 5 `Signal` objects (mirrors
Layer 1's `macro` pillar). Stubs are emitted as `Signal(score=0, metadata=
{"status": "stub", ...})` so the layer score honestly reflects partial
coverage *without* renormalizing weights (per user direction: stubs mute
the layer, they don't disappear).

**ETFs are not bypassed**: Layer 3 applies to every ticker, including SPY
and XLE. Pure technical signals don't care about per-name fundamentals.

**RSI implementation note**: pandas-ta isn't available on Python 3.14 (no
numba wheels). We compute Wilder-smoothed RSI directly from the close list
— the formula is short and unambiguous and matches what pandas-ta does on
default settings.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import structlog

from src.scoring.base import LayerScore, PillarScore, Signal
from src.sources.yfinance_src import PriceHistory

if TYPE_CHECKING:
    from src.backtest.weights_config import WeightsConfig
    from src.sources.yfinance_src import YFinanceSource

logger = structlog.get_logger(__name__)


# ===== Weights (SPEC §7) =====

LAYER3_SIGNAL_WEIGHTS: dict[str, float] = {
    "support_resistance_distance": 0.25,
    "volume_profile": 0.20,
    "options_skew": 0.20,
    "rsi_weekly": 0.20,
    "realized_vol_regime": 0.15,
}
assert sum(LAYER3_SIGNAL_WEIGHTS.values()) == 1.0, "Layer 3 weights must sum to 1.0"

LAYER3_WEIGHT_IN_TOTAL: float = 0.20

# Daily/weekly history window sizes — tuned to the longest indicator we run.
DAILY_PERIOD = "1y"
WEEKLY_PERIOD = "5y"
REALIZED_VOL_WINDOW = 30  # trading days
REALIZED_VOL_HISTORY = 252  # ~1 trading year for percentile context
RSI_PERIOD = 14


# ===== Indicator math =====


def _closes(history: PriceHistory) -> list[float]:
    return [p.close for p in history.points if not math.isnan(p.close)]


def _wilder_rsi(closes: list[float], period: int = RSI_PERIOD) -> float | None:
    """Wilder-smoothed RSI on the supplied close series.

    Returns `None` if there isn't enough history (`period + 1` closes).
    `100.0` when there are no down moves in the window (saturated).
    """
    if len(closes) < period + 1:
        return None
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]

    # Seed with the first `period` simple averages.
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    # Then Wilder-smooth across the rest of the history.
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def _sma(closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    return sum(closes[-n:]) / float(n)


def _rolling_annualized_vol(returns: list[float], window: int) -> float | None:
    if len(returns) < window:
        return None
    tail = returns[-window:]
    mean = sum(tail) / len(tail)
    var = sum((r - mean) ** 2 for r in tail) / len(tail)
    return math.sqrt(var) * math.sqrt(252)


def _historical_vol_series(returns: list[float], window: int, history: int) -> list[float]:
    """Compute the rolling annualized-vol series over the last `history` points."""
    out: list[float] = []
    n = len(returns)
    start = max(window, n - history)
    for i in range(start, n + 1):
        slice_ = returns[i - window : i]
        if len(slice_) < window:
            continue
        mean = sum(slice_) / window
        var = sum((r - mean) ** 2 for r in slice_) / window
        out.append(math.sqrt(var) * math.sqrt(252))
    return out


def _percentile_rank(value: float, series: list[float]) -> float:
    """Fraction of `series` strictly less than `value` (0..1)."""
    if not series:
        return 0.5
    n_below = sum(1 for v in series if v < value)
    return n_below / len(series)


# ===== Signal scorers =====


def _build_signal(
    name: str,
    value: float,
    score: float,
    source: str,
    timestamp: datetime,
    metadata: dict[str, object] | None = None,
) -> Signal:
    return Signal(
        name=name,
        value=value,
        score=score,
        weight=LAYER3_SIGNAL_WEIGHTS[name],
        source=source,
        timestamp=timestamp,
        metadata=metadata or {},
    )


def compute_support_resistance_distance(daily: PriceHistory, as_of: datetime) -> Signal:
    """Score price location vs daily SMA50 and SMA200 (SPEC §7).

    Logic (user-supplied):
      - within ±2% of SMA50 → +2 if at/above, +1 if just below
      - 2-5% above SMA50    → +1
      - 5-10% above SMA50   → 0
      - >10% above SMA50    → -1 (over-extended)
      - below SMA50 but above SMA200 → 0
      - below both          → -2
    """
    closes = _closes(daily)
    if not closes:
        return _build_signal(
            "support_resistance_distance",
            0.0,
            0.0,
            "yfinance:history(daily)",
            as_of,
            metadata={"missing_data": True, "reason": "empty daily history"},
        )
    price = closes[-1]
    sma50 = _sma(closes, 50)
    sma200 = _sma(closes, 200)
    if sma50 is None:
        return _build_signal(
            "support_resistance_distance",
            price,
            0.0,
            "yfinance:history(daily)",
            as_of,
            metadata={
                "missing_data": True,
                "reason": "<50 daily closes for SMA50",
                "n_closes": len(closes),
            },
        )

    pct50 = (price - sma50) / sma50
    score: float
    if abs(pct50) <= 0.02:
        score = 2.0 if price >= sma50 else 1.0
    elif 0.02 < pct50 <= 0.05:
        score = 1.0
    elif 0.05 < pct50 <= 0.10:
        score = 0.0
    elif pct50 > 0.10:
        score = -1.0
    else:
        # price < sma50
        if sma200 is not None and price >= sma200:
            score = 0.0
        elif sma200 is not None and price < sma200:
            score = -2.0
        else:
            score = -1.0  # below SMA50, SMA200 unknown — partial penalty

    return _build_signal(
        "support_resistance_distance",
        price,
        score,
        "yfinance:history(daily)",
        as_of,
        metadata={
            "price": price,
            "sma50": sma50,
            "sma200": sma200,
            "pct_to_sma50": pct50,
        },
    )


def compute_rsi_weekly(weekly: PriceHistory, as_of: datetime) -> Signal:
    """RSI-14 on weekly closes. Contrarian — oversold is bullish (SPEC §7)."""
    closes = _closes(weekly)
    rsi = _wilder_rsi(closes, RSI_PERIOD)
    if rsi is None:
        return _build_signal(
            "rsi_weekly",
            0.0,
            0.0,
            "yfinance:history(weekly)",
            as_of,
            metadata={
                "missing_data": True,
                "reason": "<15 weekly closes for RSI-14",
                "n_closes": len(closes),
            },
        )

    if rsi < 30:
        score = 2.0
    elif rsi < 40:
        score = 1.0
    elif rsi <= 60:
        score = 0.0
    elif rsi <= 70:
        score = -1.0
    else:
        score = -2.0

    return _build_signal(
        "rsi_weekly",
        rsi,
        score,
        "yfinance:history(weekly)",
        as_of,
        metadata={"rsi": rsi, "period": RSI_PERIOD},
    )


def compute_realized_vol_regime(daily: PriceHistory, as_of: datetime) -> Signal:
    """30d annualized realized vol, percentile-ranked against the last 252d (SPEC §7).

    - Compressed (<p25)  → +1 (potential breakout setup)
    - Normal              → 0
    - Elevated (>p75)    → -1 (don't chase entries into high vol)
    """
    closes = _closes(daily)
    if len(closes) < REALIZED_VOL_WINDOW + 1:
        return _build_signal(
            "realized_vol_regime",
            0.0,
            0.0,
            "yfinance:history(daily)",
            as_of,
            metadata={
                "missing_data": True,
                "reason": f"<{REALIZED_VOL_WINDOW + 1} daily closes",
            },
        )
    returns = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
    current = _rolling_annualized_vol(returns, REALIZED_VOL_WINDOW)
    series = _historical_vol_series(returns, REALIZED_VOL_WINDOW, REALIZED_VOL_HISTORY)
    if current is None or len(series) < 30:
        return _build_signal(
            "realized_vol_regime",
            current or 0.0,
            0.0,
            "yfinance:history(daily)",
            as_of,
            metadata={
                "missing_data": True,
                "reason": "insufficient daily history for vol percentile",
                "series_len": len(series),
            },
        )

    rank = _percentile_rank(current, series)
    if rank < 0.25:
        score = 1.0
    elif rank > 0.75:
        score = -1.0
    else:
        score = 0.0

    return _build_signal(
        "realized_vol_regime",
        current,
        score,
        "yfinance:history(daily)",
        as_of,
        metadata={
            "annualized_vol_30d": current,
            "percentile_rank": rank,
            "history_n": len(series),
        },
    )


# ===== Stubs (SPEC §7 — implemented in later sprint) =====


def compute_volume_profile(as_of: datetime) -> Signal:
    """Stub. Real impl needs accumulation/distribution analysis vs prior swings."""
    return _build_signal(
        "volume_profile",
        0.0,
        0.0,
        "stub",
        as_of,
        metadata={
            "status": "stub",
            "reason": "requires accumulation/distribution analysis",
        },
    )


def compute_options_skew(as_of: datetime) -> Signal:
    """Stub. Real impl needs options chain parsing (skew, term structure, IV rank)."""
    return _build_signal(
        "options_skew",
        0.0,
        0.0,
        "stub",
        as_of,
        metadata={
            "status": "stub",
            "reason": "requires options chain parsing",
        },
    )


# ===== Aggregator =====


def aggregate_layer3(signals: list[Signal], as_of: datetime) -> LayerScore:
    """Build the Layer 3 `LayerScore` from the 5 signals (no renormalization).

    Wraps the signals in a single `timing` pillar (mirrors Layer 1's shape).
    """
    weighted = sum(s.score * s.weight for s in signals)
    weighted = max(-2.0, min(2.0, weighted))

    active = sum(1 for s in signals if s.metadata.get("status") != "stub")
    stubbed = len(signals) - active

    pillar = PillarScore(
        pillar="timing",
        score=weighted,
        weight=1.0,
        signals=signals,
        metadata={"active_signals": active, "stubbed_signals": stubbed},
    )

    return LayerScore(
        layer="timing",
        score=weighted,
        weight=LAYER3_WEIGHT_IN_TOTAL,
        pillars=[pillar],
        computed_at=as_of,
        metadata={"signals_active": active, "signals_stubbed": stubbed},
    )


def _apply_layer3_weight_override(
    signals: list[Signal], override: WeightsConfig | None
) -> list[Signal]:
    """If `override.layer3_signal_weights` is set, replace each signal's weight.

    Logs a warning for any override key that doesn't match a real signal name —
    the production weight survives, but a silent typo (e.g. `rsi_week`) would
    otherwise look like the override "worked" while changing nothing.
    """
    if override is None or override.layer3_signal_weights is None:
        return signals
    weights = override.layer3_signal_weights
    known = {sig.name for sig in signals}
    unknown = set(weights) - known
    if unknown:
        logger.warning(
            "layer3_weight_override_unknown_signals",
            unknown=sorted(unknown),
            known=sorted(known),
        )
    out: list[Signal] = []
    for sig in signals:
        if sig.name in weights and sig.weight != weights[sig.name]:
            out.append(sig.model_copy(update={"weight": weights[sig.name]}))
        else:
            out.append(sig)
    return out


async def compute_layer3(
    ticker: str,
    *,
    yfin: YFinanceSource,
    as_of: datetime | None = None,
    weights_override: WeightsConfig | None = None,
) -> LayerScore:
    """End-to-end Layer 3: fetch OHLCV → score 5 signals → aggregate.

    Unlike Layer 2, ETFs are *not* bypassed — pure technical signals apply
    to every ticker (SPY/XLE included).

    `weights_override.layer3_signal_weights`, when supplied, replaces the
    production per-signal weights before aggregation.
    """
    normalized = ticker.upper()
    ts = as_of or datetime.now(UTC)

    logger.info("layer3_compute_start", ticker=normalized)

    daily, weekly = await _fetch_layer3_inputs(yfin, normalized)

    signals = [
        compute_support_resistance_distance(daily, ts),
        compute_volume_profile(ts),
        compute_options_skew(ts),
        compute_rsi_weekly(weekly, ts),
        compute_realized_vol_regime(daily, ts),
    ]
    signals = _apply_layer3_weight_override(signals, weights_override)

    score = aggregate_layer3(signals, ts)
    logger.info(
        "layer3_compute_done",
        ticker=normalized,
        score=score.score,
        signals_active=score.metadata.get("signals_active"),
        signals_stubbed=score.metadata.get("signals_stubbed"),
    )
    return score


async def _fetch_layer3_inputs(
    yfin: YFinanceSource, ticker: str
) -> tuple[PriceHistory, PriceHistory]:
    """Fetch daily (1y) + weekly (5y) OHLCV in parallel."""
    import asyncio

    return await asyncio.gather(
        yfin.fetch_history(ticker, period=DAILY_PERIOD, interval="1d"),
        yfin.fetch_history(ticker, period=WEEKLY_PERIOD, interval="1wk"),
    )


__all__ = [
    "DAILY_PERIOD",
    "LAYER3_SIGNAL_WEIGHTS",
    "LAYER3_WEIGHT_IN_TOTAL",
    "REALIZED_VOL_HISTORY",
    "REALIZED_VOL_WINDOW",
    "RSI_PERIOD",
    "WEEKLY_PERIOD",
    "aggregate_layer3",
    "compute_layer3",
    "compute_options_skew",
    "compute_realized_vol_regime",
    "compute_rsi_weekly",
    "compute_support_resistance_distance",
    "compute_volume_profile",
]
