"""Unit tests for `compute_sentiment_contrarian` (SPEC §6, Layer 2).

The pillar is a pure function over pre-fetched data objects — these tests
mock the source-level inputs (TrendSeries, ShortInterest, options ratio,
insider transactions) and exercise the threshold logic, ETF defense, and
degradation paths (missing data, google_trends_unavailable).
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from src.scoring.base import PillarScore
from src.scoring.layer2_selection import (
    SENTIMENT_CONTRARIAN_PILLAR_WEIGHT,
    compute_sentiment_contrarian,
)
from src.sources.google_trends import TrendSeries
from src.sources.openinsider import InsiderTransaction
from src.sources.yfinance_src import ShortInterest

NOW = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)


def _trend(values: list[float]) -> TrendSeries:
    return TrendSeries(ticker="X", keyword="X stock", weekly_values=values)


def _flat_trend(value: float, n: int = 52) -> TrendSeries:
    """A trend series where the latest value is `value` and the rest is
    a calibrated stair so percentile math works deterministically.

    Builds n-1 baseline points evenly spaced [0..50], then appends `value`.
    """
    base = [float(i) for i in range(n - 1)]
    return _trend([*base, value])


def _buy_tx(name: str, days_ago: int) -> InsiderTransaction:
    return InsiderTransaction(
        ticker="X",
        filing_date=NOW.date(),
        date=date(NOW.year, NOW.month, NOW.day) if days_ago == 0 else NOW.date(),
        insider_name=name,
        role="CEO",
        transaction_type="P",
        shares=1000,
        price=100.0,
        value_usd=100_000.0,
    )


# ===== ETF defense =====


def test_etf_returns_zero_weight_skip() -> None:
    """SPY → score=0, weight=0, skipped metadata regardless of inputs."""
    p = compute_sentiment_contrarian(
        "SPY",
        trend=_trend([10.0, 20.0]),
        short_interest=ShortInterest(ticker="SPY", short_percent_of_float=0.10),
        put_call_ratio=1.0,
        insider_transactions=[],
        as_of=NOW,
    )
    assert isinstance(p, PillarScore)
    assert p.pillar == "sentiment_contrarian"
    assert p.score == 0.0
    assert p.weight == 0.0
    assert p.metadata.get("skipped") is True
    assert "ETF" in p.metadata["reason"]


# ===== google_trends_extreme thresholds =====


def test_google_trends_extreme_high_is_contrarian_bearish() -> None:
    """Latest value at percentile >85 → -2 (retail FOMO)."""
    trend = _flat_trend(100.0)  # latest > all of 0..50 → 100th percentile
    p = compute_sentiment_contrarian(
        "NVDA",
        trend=trend,
        short_interest=ShortInterest(ticker="NVDA"),
        put_call_ratio=None,
        insider_transactions=[],
        as_of=NOW,
    )
    gt = next(s for s in p.signals if s.name == "google_trends_extreme")
    assert gt.score == -2.0
    assert gt.metadata["percentile_52w"] > 85.0


def test_google_trends_low_is_contrarian_bullish() -> None:
    """Latest value below the 15th percentile → +2."""
    # latest 0.5 sits below most of the 0..50 baseline → very low percentile
    trend = _flat_trend(0.5)
    p = compute_sentiment_contrarian(
        "MELI",
        trend=trend,
        short_interest=ShortInterest(ticker="MELI"),
        put_call_ratio=None,
        insider_transactions=[],
        as_of=NOW,
    )
    gt = next(s for s in p.signals if s.name == "google_trends_extreme")
    assert gt.score == 2.0
    assert gt.metadata["percentile_52w"] < 15.0


def test_google_trends_unavailable_degrades_to_zero() -> None:
    """trend=None (post-retry failure) → score=0 + google_trends_unavailable flag."""
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=None,
        short_interest=ShortInterest(ticker="MSFT"),
        put_call_ratio=None,
        insider_transactions=[],
        as_of=NOW,
    )
    gt = next(s for s in p.signals if s.name == "google_trends_extreme")
    assert gt.score == 0.0
    assert gt.metadata["google_trends_unavailable"] is True


# ===== short_interest_dynamics =====


def test_high_short_with_insider_buying_is_squeeze_setup() -> None:
    """SI >15% + insider buying → +2 (squeeze)."""
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=None,
        short_interest=ShortInterest(ticker="MSFT", short_percent_of_float=0.20),
        put_call_ratio=None,
        insider_transactions=[_buy_tx("ceo", 5)],
        as_of=NOW,
    )
    si = next(s for s in p.signals if s.name == "short_interest_dynamics")
    assert si.score == 2.0
    assert si.metadata["rationale"] == "squeeze_setup_high_short_plus_insider_buying"


def test_high_short_no_insider_is_mild_negative() -> None:
    """SI >15% without insider context → -1."""
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=None,
        short_interest=ShortInterest(ticker="MSFT", short_percent_of_float=0.20),
        put_call_ratio=None,
        insider_transactions=[],
        as_of=NOW,
    )
    si = next(s for s in p.signals if s.name == "short_interest_dynamics")
    assert si.score == -1.0


def test_short_interest_missing_degrades_to_zero() -> None:
    """shortPercentOfFloat missing → score=0 + missing_data flag."""
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=None,
        short_interest=ShortInterest(ticker="MSFT"),  # all None
        put_call_ratio=None,
        insider_transactions=[],
        as_of=NOW,
    )
    si = next(s for s in p.signals if s.name == "short_interest_dynamics")
    assert si.score == 0.0
    assert si.metadata["missing_data"] is True


# ===== put_call_ratio =====


def test_put_call_high_is_contrarian_bullish() -> None:
    """ratio > 1.5 → +1 (fear extreme)."""
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=None,
        short_interest=ShortInterest(ticker="MSFT"),
        put_call_ratio=2.0,
        insider_transactions=[],
        as_of=NOW,
    )
    pc = next(s for s in p.signals if s.name == "put_call_ratio")
    assert pc.score == 1.0


def test_put_call_low_is_contrarian_bearish() -> None:
    """ratio < 0.5 → -1 (call euphoria)."""
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=None,
        short_interest=ShortInterest(ticker="MSFT"),
        put_call_ratio=0.3,
        insider_transactions=[],
        as_of=NOW,
    )
    pc = next(s for s in p.signals if s.name == "put_call_ratio")
    assert pc.score == -1.0


def test_put_call_missing_degrades_to_zero() -> None:
    """No options chain → score=0 + missing_data flag."""
    p = compute_sentiment_contrarian(
        "VIST",
        trend=None,
        short_interest=ShortInterest(ticker="VIST"),
        put_call_ratio=None,
        insider_transactions=[],
        as_of=NOW,
    )
    pc = next(s for s in p.signals if s.name == "put_call_ratio")
    assert pc.score == 0.0
    assert pc.metadata["missing_data"] is True


# ===== Structural invariants =====


def test_pillar_weight_matches_spec_constant() -> None:
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=None,
        short_interest=ShortInterest(ticker="MSFT"),
        put_call_ratio=None,
        insider_transactions=[],
        as_of=NOW,
    )
    assert p.pillar == "sentiment_contrarian"
    assert p.weight == SENTIMENT_CONTRARIAN_PILLAR_WEIGHT == 0.15


def test_pillar_score_in_valid_range() -> None:
    """No combination of inputs should push the pillar score out of [-2, 2]."""
    # Worst-case bearish: SI >15% no insider (-1) + GT extreme (-2) + PC euphoria (-1)
    trend = _flat_trend(100.0)
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=trend,
        short_interest=ShortInterest(ticker="MSFT", short_percent_of_float=0.20),
        put_call_ratio=0.3,
        insider_transactions=[],
        as_of=NOW,
    )
    assert -2.0 <= p.score <= 2.0


def test_social_sentiment_stub_signal_present() -> None:
    """The 4th signal (social_sentiment_zscore) stays as an explicit stub."""
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=None,
        short_interest=ShortInterest(ticker="MSFT"),
        put_call_ratio=None,
        insider_transactions=[],
        as_of=NOW,
    )
    social = next(s for s in p.signals if s.name == "social_sentiment_zscore")
    assert social.weight == 0.0
    assert social.metadata.get("pending") is True


def test_signal_weights_inside_pillar_sum_to_one() -> None:
    p = compute_sentiment_contrarian(
        "MSFT",
        trend=None,
        short_interest=ShortInterest(ticker="MSFT"),
        put_call_ratio=None,
        insider_transactions=[],
        as_of=NOW,
    )
    assert sum(s.weight for s in p.signals) == pytest.approx(1.0)
