"""Unit tests for `compute_valuation` (SPEC §6, Layer 2).

Mocks `ValuationInfo` and the 10y treasury yield directly — the pillar is
a pure function over those inputs.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from src.scoring.base import PillarScore
from src.scoring.layer2_selection import (
    VALUATION_PILLAR_WEIGHT,
    compute_valuation,
)
from src.sources.yfinance_src import ValuationInfo

NOW = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)


# ===== ETF defense =====


def test_etf_returns_zero_weight_skip() -> None:
    p = compute_valuation(
        "XLE",
        valuation_info=ValuationInfo(ticker="XLE", trailing_pe=15.0, forward_pe=14.0),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    assert isinstance(p, PillarScore)
    assert p.pillar == "valuation"
    assert p.score == 0.0
    assert p.weight == 0.0
    assert p.metadata.get("skipped") is True


# ===== pe_vs_own_historical =====


def test_pe_forward_much_lower_means_growth_priced_in() -> None:
    """forward/trailing < 0.85 → +1."""
    p = compute_valuation(
        "NVDA",
        valuation_info=ValuationInfo(
            ticker="NVDA", trailing_pe=80.0, forward_pe=60.0, peg_ratio=1.5
        ),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    pe = next(s for s in p.signals if s.name == "pe_vs_own_historical")
    assert pe.score == 1.0


def test_pe_forward_much_higher_means_expectation_degradation() -> None:
    """forward/trailing ≥ 1.50 → -2 (analyst downgrades baked in)."""
    p = compute_valuation(
        "X",
        valuation_info=ValuationInfo(ticker="X", trailing_pe=10.0, forward_pe=20.0),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    pe = next(s for s in p.signals if s.name == "pe_vs_own_historical")
    assert pe.score == -2.0


def test_pe_missing_degrades_to_zero_with_pe_not_meaningful_flag() -> None:
    """No PE (BRK.B / negative earnings) → score=0 + pe_not_meaningful."""
    p = compute_valuation(
        "BRK.B",
        valuation_info=ValuationInfo(ticker="BRK.B"),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    pe = next(s for s in p.signals if s.name == "pe_vs_own_historical")
    assert pe.score == 0.0
    assert "pe_not_meaningful" in pe.metadata["reason"]


# ===== fcf_yield_vs_10y =====


def test_fcf_yield_far_above_treasury_is_attractive() -> None:
    """Spread > 3pp → +2."""
    # FCF $100B, mcap $1T → 10% yield. 10y at 4.3 → spread 5.7pp.
    p = compute_valuation(
        "MSFT",
        valuation_info=ValuationInfo(
            ticker="MSFT",
            trailing_pe=30.0,
            forward_pe=28.0,
            free_cash_flow=100_000_000_000,
            market_cap=1_000_000_000_000,
        ),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    fcf = next(s for s in p.signals if s.name == "fcf_yield_vs_10y")
    assert fcf.score == 2.0
    assert fcf.metadata["spread_pp"] > 3.0


def test_fcf_yield_below_treasury_is_negative() -> None:
    """Spread < -1pp → -1."""
    # FCF $10B, mcap $1T → 1% yield. 10y at 4.3 → spread -3.3pp.
    p = compute_valuation(
        "X",
        valuation_info=ValuationInfo(
            ticker="X",
            trailing_pe=30.0,
            forward_pe=30.0,
            free_cash_flow=10_000_000_000,
            market_cap=1_000_000_000_000,
        ),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    fcf = next(s for s in p.signals if s.name == "fcf_yield_vs_10y")
    assert fcf.score == -1.0


def test_fcf_yield_missing_treasury_degrades() -> None:
    """No 10y → score=0 + missing_data."""
    p = compute_valuation(
        "MSFT",
        valuation_info=ValuationInfo(
            ticker="MSFT",
            free_cash_flow=50_000_000_000,
            market_cap=2_000_000_000_000,
        ),
        ten_year_yield_pct=None,
        as_of=NOW,
    )
    fcf = next(s for s in p.signals if s.name == "fcf_yield_vs_10y")
    assert fcf.score == 0.0
    assert fcf.metadata["missing_data"] is True


# ===== peg_ratio =====


def test_peg_below_one_is_positive() -> None:
    p = compute_valuation(
        "X",
        valuation_info=ValuationInfo(ticker="X", peg_ratio=0.7),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    peg = next(s for s in p.signals if s.name == "peg_ratio")
    assert peg.score == 1.0


def test_peg_high_is_strong_negative() -> None:
    p = compute_valuation(
        "X",
        valuation_info=ValuationInfo(ticker="X", peg_ratio=3.5),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    peg = next(s for s in p.signals if s.name == "peg_ratio")
    assert peg.score == -2.0


def test_peg_none_degrades_to_zero() -> None:
    p = compute_valuation(
        "BRK.B",
        valuation_info=ValuationInfo(ticker="BRK.B", peg_ratio=None),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    peg = next(s for s in p.signals if s.name == "peg_ratio")
    assert peg.score == 0.0
    assert peg.metadata["missing_data"] is True


# ===== Structural invariants =====


def test_pillar_weight_matches_spec_constant() -> None:
    p = compute_valuation(
        "MSFT",
        valuation_info=ValuationInfo(ticker="MSFT"),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    assert p.pillar == "valuation"
    assert p.weight == VALUATION_PILLAR_WEIGHT == 0.10


def test_pillar_score_in_valid_range() -> None:
    """Worst-case bearish: PE forward >> trailing (-2) + FCF below treasury (-1)
    + PEG very high (-2). All weights still produce a clamped score in [-2, 2].
    """
    p = compute_valuation(
        "X",
        valuation_info=ValuationInfo(
            ticker="X",
            trailing_pe=10.0,
            forward_pe=20.0,
            peg_ratio=4.0,
            free_cash_flow=1_000_000_000,
            market_cap=1_000_000_000_000,  # 0.1% yield, vs 4.3% 10y → -4.2pp spread
        ),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    assert -2.0 <= p.score <= 2.0


def test_signal_weights_inside_pillar_sum_to_one() -> None:
    p = compute_valuation(
        "MSFT",
        valuation_info=ValuationInfo(ticker="MSFT"),
        ten_year_yield_pct=4.3,
        as_of=NOW,
    )
    assert sum(s.weight for s in p.signals) == pytest.approx(1.0)
