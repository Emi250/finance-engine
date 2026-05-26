"""Unit tests for src/scoring/filters.py — the Layer 2 eliminating filters."""

from __future__ import annotations

import pytest
from src.scoring.filters import (
    ELIMINATING_FILTERS,
    TickerFilterInput,
    apply_filters,
)


def _passing_input(**overrides: object) -> TickerFilterInput:
    """A ticker that passes every filter by default."""
    base: dict[str, object] = {
        "ticker": "MSFT",
        "volume_30d_avg": 30_000_000,
        "insider_net_value_30d": 1_000_000,
        "eps_revisions_up_pct_90d": 60.0,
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
        "eps_revisions_negative_90d",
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


def test_eps_revisions_below_30pct_fails() -> None:
    passes, reasons = apply_filters(_passing_input(eps_revisions_up_pct_90d=29.9))
    assert passes is False
    assert any("eps_revisions_up_pct_90d" in r for r in reasons)


def test_eps_revisions_at_30pct_passes() -> None:
    passes, _ = apply_filters(_passing_input(eps_revisions_up_pct_90d=30.0))
    assert passes is True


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


def test_smallcap_excluded_by_default() -> None:
    passes, reasons = apply_filters(_passing_input(market_cap=499_000_000, small_cap_opt_in=False))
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
            eps_revisions_up_pct_90d=10.0,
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


def test_eps_revisions_capped_at_100() -> None:
    with pytest.raises(ValueError):
        TickerFilterInput(ticker="X", eps_revisions_up_pct_90d=101)
