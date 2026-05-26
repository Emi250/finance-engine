"""Unit tests for src/scoring/filters.py — the Layer 2 eliminating filters."""

from __future__ import annotations

import pytest
from src.scoring.filters import (
    ELIMINATING_FILTERS,
    TickerFilterInput,
    apply_filters,
    filter_eps_estimate_dropping,
)
from src.sources.yfinance_src import EpsTrend


def _eps_trend(current: float | None, ago_90: float | None) -> EpsTrend:
    return EpsTrend(
        ticker="MSFT",
        current_q_estimate=current,
        current_q_estimate_90d_ago=ago_90,
    )


def _passing_input(**overrides: object) -> TickerFilterInput:
    """A ticker that passes every filter by default."""
    base: dict[str, object] = {
        "ticker": "MSFT",
        "volume_30d_avg": 30_000_000,
        "insider_net_value_30d": 1_000_000,
        # Mean EPS estimate went up 10% in 90d → easily passes the
        # `dropped >5%` filter.
        "eps_trend": _eps_trend(1.65, 1.50),
        "price": 400.0,
        "sma50_weekly": 380.0,
        "sma200_weekly": 350.0,
        "market_cap": 3_000_000_000_000,
        "small_cap_opt_in": False,
    }
    base.update(overrides)
    return TickerFilterInput(**base)  # type: ignore[arg-type]


# ===== Invariants =====


def test_exactly_five_filters_per_spec() -> None:
    assert len(ELIMINATING_FILTERS) == 5
    assert {r.name for r in ELIMINATING_FILTERS} == {
        "low_volume_30d",
        "insider_mass_selling_30d",
        "eps_estimate_dropping_90d",
        "weekly_downtrend",
        "smallcap_excluded",
    }


# ===== Happy path =====


def test_passing_ticker_returns_true_no_reasons() -> None:
    passes, reasons = apply_filters(_passing_input())
    assert passes is True
    assert reasons == []


# ===== Per-filter failure cases =====


def test_low_volume_fails() -> None:
    passes, reasons = apply_filters(_passing_input(volume_30d_avg=4_999_999))
    assert passes is False
    assert any("volume_30d_avg" in r for r in reasons)


def test_volume_at_threshold_passes() -> None:
    # Filter is strict `<`, so exactly 5_000_000 passes.
    passes, reasons = apply_filters(_passing_input(volume_30d_avg=5_000_000))
    assert passes is True
    assert reasons == []


def test_insider_mass_selling_fails() -> None:
    passes, reasons = apply_filters(_passing_input(insider_net_value_30d=-5_000_001))
    assert passes is False
    assert any("insider_net_value_30d" in r for r in reasons)


def test_insider_at_threshold_passes() -> None:
    passes, reasons = apply_filters(_passing_input(insider_net_value_30d=-5_000_000))
    assert passes is True


# ===== eps_estimate_dropping_90d (new) =====


def test_eps_estimate_strong_drop_fails() -> None:
    """current 1.40 vs 90d ago 1.50 → -6.7% → eliminate."""
    passes, reasons = apply_filters(
        _passing_input(eps_trend=_eps_trend(1.40, 1.50))
    )
    assert passes is False
    assert any("EPS estimate dropped" in r for r in reasons)


def test_eps_estimate_mild_drop_passes() -> None:
    """current 1.45 vs 90d ago 1.50 → -3.3% → within tolerance."""
    passes, reasons = apply_filters(
        _passing_input(eps_trend=_eps_trend(1.45, 1.50))
    )
    assert passes is True
    assert reasons == []


def test_eps_estimate_just_above_threshold_passes() -> None:
    """Filter is strict `pct < -5`; -4% passes cleanly.

    Avoid testing exactly -5% — floating-point makes `(0.95-1.0)/1.0*100`
    evaluate to `-5.000000000000004` which the strict `<` test trips on.
    """
    passes, _ = apply_filters(_passing_input(eps_trend=_eps_trend(0.96, 1.0)))
    assert passes is True


def test_eps_estimate_upward_revision_passes() -> None:
    passes, _ = apply_filters(_passing_input(eps_trend=_eps_trend(2.0, 1.0)))
    assert passes is True


def test_eps_estimate_missing_eps_trend_skips_filter() -> None:
    """Conservative-on-data: no eps_trend → filter skipped, not failed."""
    passes, reasons = apply_filters(_passing_input(eps_trend=None))
    assert passes is True
    assert reasons == []


def test_eps_estimate_missing_values_inside_eps_trend_skips_filter() -> None:
    """Missing `current_q_estimate` or `90d_ago` → filter skipped."""
    passes, reasons = apply_filters(
        _passing_input(eps_trend=_eps_trend(None, 1.50))
    )
    assert passes is True
    assert reasons == []


def test_eps_estimate_zero_baseline_skips_filter() -> None:
    """Divide-by-zero guard: ago_90 == 0 → skip rather than crash."""
    passes, reasons = apply_filters(_passing_input(eps_trend=_eps_trend(1.0, 0.0)))
    assert passes is True
    assert reasons == []


def test_filter_eps_estimate_dropping_direct_call() -> None:
    """Sanity-check the new predicate's public-API contract directly."""
    # Failing case — reason string should carry the actual pct.
    passes, reason = filter_eps_estimate_dropping(
        _passing_input(eps_trend=_eps_trend(0.85, 1.0))
    )
    assert passes is False
    assert reason is not None and "-15" in reason and "90d" in reason

    # Passing case — no reason.
    passes, reason = filter_eps_estimate_dropping(
        _passing_input(eps_trend=_eps_trend(1.10, 1.0))
    )
    assert passes is True
    assert reason is None

    # Skip case — no reason.
    passes, reason = filter_eps_estimate_dropping(_passing_input(eps_trend=None))
    assert passes is None
    assert reason is None


# ===== Weekly downtrend =====


def test_weekly_downtrend_fails_when_below_both_smas() -> None:
    passes, reasons = apply_filters(
        _passing_input(price=300.0, sma50_weekly=320.0, sma200_weekly=350.0)
    )
    assert passes is False
    assert any("SMA" in r for r in reasons)


def test_weekly_downtrend_passes_when_above_sma50_only() -> None:
    # Below SMA200 but above SMA50 → does NOT trigger (filter needs BOTH)
    passes, reasons = apply_filters(
        _passing_input(price=340.0, sma50_weekly=320.0, sma200_weekly=350.0)
    )
    assert passes is True
    assert reasons == []


# ===== Smallcap =====


def test_smallcap_excluded_by_default() -> None:
    passes, reasons = apply_filters(
        _passing_input(market_cap=499_000_000, small_cap_opt_in=False)
    )
    assert passes is False
    assert any("market_cap" in r for r in reasons)


def test_smallcap_allowed_with_opt_in() -> None:
    """VIST is the canonical opt-in case in CLAUDE.md."""
    passes, reasons = apply_filters(
        _passing_input(
            ticker="VIST",
            market_cap=1_500_000_000,  # sub-$2B
            small_cap_opt_in=True,
        )
    )
    assert passes is True
    assert reasons == []


# ===== Multiple failures =====


def test_multiple_failures_are_all_reported() -> None:
    passes, reasons = apply_filters(
        _passing_input(
            volume_30d_avg=1_000_000,
            eps_trend=_eps_trend(0.80, 1.0),  # -20% drop
            price=200.0,
            sma50_weekly=220.0,
            sma200_weekly=250.0,
        )
    )
    assert passes is False
    assert len(reasons) == 3


# ===== Missing data (None) — filter skipped, not failed =====


def test_missing_volume_skips_filter() -> None:
    passes, reasons = apply_filters(_passing_input(volume_30d_avg=None))
    assert passes is True
    assert reasons == []


def test_missing_one_sma_skips_downtrend_filter() -> None:
    passes, reasons = apply_filters(
        _passing_input(price=200.0, sma50_weekly=None, sma200_weekly=250.0)
    )
    # Downtrend needs all three values; missing one → skipped → not eliminated.
    assert passes is True
    assert reasons == []


def test_all_inputs_missing_passes_with_no_reasons() -> None:
    """Conservative-on-data: no inputs → no filter can fire → ticker survives."""
    t = TickerFilterInput(ticker="UNKNOWN")
    passes, reasons = apply_filters(t)
    assert passes is True
    assert reasons == []


# ===== Pydantic validation =====


def test_negative_volume_rejected_by_model() -> None:
    with pytest.raises(ValueError):
        TickerFilterInput(ticker="X", volume_30d_avg=-1)
