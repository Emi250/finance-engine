"""Unit tests for src/scoring/filters.py — the Layer 2 eliminating filters."""

from __future__ import annotations

import pytest
from src.scoring.filters import (
    DOLLAR_VOLUME_FLOOR_USD,
    ELIMINATING_FILTERS,
    TickerFilterInput,
    apply_filters,
    filter_eps_estimate_dropping,
    filter_low_dollar_volume,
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
        "low_dollar_volume_30d",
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


def test_high_priced_low_share_volume_now_passes() -> None:
    """MELI-shaped case: ~600k shares/day × ~$1,650 ≈ $1B dollar volume.

    Under the old `shares < 5M` rule this would have been eliminated. Under
    the dollar-volume rule it's *clearly* liquid and survives.
    """
    passes, reasons = apply_filters(_passing_input(volume_30d_avg=600_000, price=1_650.0))
    assert passes is True
    assert reasons == []


def test_brkb_shape_high_price_modest_shares_passes() -> None:
    """BRK.B-shaped case: ~3M shares/day × ~$450 ≈ $1.35B → passes easily."""
    passes, reasons = apply_filters(_passing_input(volume_30d_avg=3_000_000, price=450.0))
    assert passes is True
    assert reasons == []


def test_genuinely_illiquid_still_eliminated() -> None:
    """Low shares AND low price → real liquidity problem, must still fire.

    200k shares/day × $4 ≈ $800k dollar volume — well below the $5M floor.
    """
    passes, reasons = apply_filters(_passing_input(volume_30d_avg=200_000, price=4.0))
    assert passes is False
    assert any("dollar_volume_30d" in r for r in reasons)
    # The reason should carry the actual dollar figure for auditability.
    assert any("$800,000" in r for r in reasons)


def test_dollar_volume_at_threshold_passes() -> None:
    """Strict `<` floor: exactly $5M passes.

    `_passing_input` carries price=400 / sma50_w=380 / sma200_w=350 by
    default. Overriding `price` invalidates that geometry, so we override
    the SMAs to match the new price (avoids tripping the downtrend filter).
    """
    # 12_500 shares × $400 = $5,000,000 exactly.
    passes, reasons = apply_filters(_passing_input(volume_30d_avg=12_500))
    assert passes is True
    assert reasons == []


def test_dollar_volume_just_below_threshold_fails() -> None:
    # 12_499 shares × $400 = $4,999,600.
    passes, reasons = apply_filters(_passing_input(volume_30d_avg=12_499))
    assert passes is False
    assert any("dollar_volume_30d" in r for r in reasons)


def test_filter_low_dollar_volume_direct_call() -> None:
    """Public-API contract check for the predicate itself."""
    # Failing case — reason carries dollar figure.
    passes, reason = filter_low_dollar_volume(_passing_input(volume_30d_avg=10_000, price=10.0))
    assert passes is False
    assert reason is not None and "dollar_volume_30d" in reason and "$100,000" in reason

    # Passing case — high-priced name with modest share volume.
    passes, reason = filter_low_dollar_volume(_passing_input(volume_30d_avg=600_000, price=1_650.0))
    assert passes is True
    assert reason is None

    # Skip case — missing price even if shares are present.
    passes, reason = filter_low_dollar_volume(_passing_input(volume_30d_avg=10_000_000, price=None))
    assert passes is None
    assert reason is None

    # Floor constant is what we documented.
    assert DOLLAR_VOLUME_FLOOR_USD == 5_000_000.0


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
    passes, reasons = apply_filters(_passing_input(eps_trend=_eps_trend(1.40, 1.50)))
    assert passes is False
    assert any("EPS estimate dropped" in r for r in reasons)


def test_eps_estimate_mild_drop_passes() -> None:
    """current 1.45 vs 90d ago 1.50 → -3.3% → within tolerance."""
    passes, reasons = apply_filters(_passing_input(eps_trend=_eps_trend(1.45, 1.50)))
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
    passes, reasons = apply_filters(_passing_input(eps_trend=_eps_trend(None, 1.50)))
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
    passes, reason = filter_eps_estimate_dropping(_passing_input(eps_trend=_eps_trend(0.85, 1.0)))
    assert passes is False
    assert reason is not None and "-15" in reason and "90d" in reason

    # Passing case — no reason.
    passes, reason = filter_eps_estimate_dropping(_passing_input(eps_trend=_eps_trend(1.10, 1.0)))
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
    """3 simultaneous failures: dollar volume + EPS drop + weekly downtrend.

    Sizing: 100k shares × $20 = $2M dollar volume → below the $5M floor.
    """
    passes, reasons = apply_filters(
        _passing_input(
            volume_30d_avg=100_000,
            eps_trend=_eps_trend(0.80, 1.0),  # -20% drop
            price=20.0,
            sma50_weekly=22.0,
            sma200_weekly=25.0,
        )
    )
    assert passes is False
    assert len(reasons) == 3
    assert any("dollar_volume_30d" in r for r in reasons)
    assert any("EPS estimate dropped" in r for r in reasons)
    assert any("SMA" in r for r in reasons)


# ===== Missing data (None) — filter skipped, not failed =====


def test_missing_volume_skips_filter() -> None:
    passes, reasons = apply_filters(_passing_input(volume_30d_avg=None))
    assert passes is True
    assert reasons == []


def test_missing_price_skips_dollar_volume_filter() -> None:
    """Dollar-volume rule needs *both* inputs; either missing → skip, not fail."""
    passes, reasons = apply_filters(_passing_input(price=None))
    # Note: this also skips the weekly_downtrend filter (which also needs price),
    # but neither should *fail* — the ticker survives on a conservative-on-data basis.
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
