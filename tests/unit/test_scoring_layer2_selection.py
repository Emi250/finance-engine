"""Unit tests for src/scoring/layer2_selection.py — smart_money pillar."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from src.scoring.base import PillarScore
from src.scoring.layer2_selection import (
    EARNINGS_MOMENTUM_PILLAR_WEIGHT,
    EARNINGS_MOMENTUM_WEIGHTS,
    INSIDER_LOOKBACK_DAYS,
    SMART_MONEY_PILLAR_WEIGHT,
    SMART_MONEY_WEIGHTS,
    InsiderTransaction,
    score_earnings_momentum,
    score_smart_money,
)
from src.sources.sec_edgar import (
    FORM_13D,
    FORM_13D_A,
    FORM_13G,
    FORM_13G_A,
    Sec13DFiling,
    Sec13DResult,
)
from src.sources.yfinance_src import (
    EarningsHistory,
    EarningsSurprise,
    EpsTrend,
    QuarterlyRevenue,
)

NOW = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)
TODAY = NOW.date()


def _buy(name: str, days_ago: int, *, value: float = 50_000.0) -> InsiderTransaction:
    """OpenInsider "P" = Purchase. `value_usd` is signed (positive for buys)."""
    trade_date = TODAY - timedelta(days=days_ago)
    return InsiderTransaction(
        ticker="MSFT",
        filing_date=trade_date,
        date=trade_date,
        insider_name=name,
        role="Director",
        transaction_type="P",
        shares=100,
        price=value / 100,
        value_usd=value,
    )


def _sell(name: str, days_ago: int, *, value: float = 50_000.0) -> InsiderTransaction:
    """OpenInsider "S" = Sale. `value_usd` is signed (negative for sells)."""
    trade_date = TODAY - timedelta(days=days_ago)
    return InsiderTransaction(
        ticker="MSFT",
        filing_date=trade_date,
        date=trade_date,
        insider_name=name,
        role="Officer",
        transaction_type="S",
        shares=-100,
        price=value / 100,
        value_usd=-value,
    )


# ===== Invariants =====


def test_smart_money_weights_sum_to_one() -> None:
    assert sum(SMART_MONEY_WEIGHTS.values()) == pytest.approx(1.0)


def test_smart_money_pillar_weight_is_30pct() -> None:
    assert SMART_MONEY_PILLAR_WEIGHT == 0.30


def test_lookback_is_90_days() -> None:
    assert INSIDER_LOOKBACK_DAYS == 90


# ===== insider_cluster_buying — main scenarios from SPEC §6 =====


def test_three_distinct_buyers_in_60d_yields_plus_two() -> None:
    """SPEC: '3+ insiders comprando últimos 90d → +2'.

    Three distinct executives bought in the last 60d → insider signal = +2.
    Pillar score = 2 * 0.40 + 0 * 0.60 = 0.80.
    """
    txns = [
        _buy("Satya Nadella", days_ago=10),
        _buy("Amy Hood", days_ago=30),
        _buy("Brad Smith", days_ago=55),
    ]
    pillar = score_smart_money("MSFT", txns, NOW)

    assert isinstance(pillar, PillarScore)
    assert pillar.pillar == "smart_money"
    assert pillar.weight == 0.30

    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.score == 2.0
    assert insider.metadata["distinct_buyers"] == 3
    assert insider.metadata["distinct_sellers"] == 0
    assert insider.metadata["lookback_days"] == 90

    # 2.0 * 0.40 = 0.80 (other 3 signals are neutral placeholders)
    assert pillar.score == pytest.approx(0.80)


def test_two_distinct_buyers_yields_plus_one() -> None:
    txns = [_buy("A", days_ago=5), _buy("B", days_ago=40)]
    pillar = score_smart_money("MSFT", txns, NOW)

    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.score == 1.0
    assert pillar.score == pytest.approx(0.40)


def test_isolated_buyer_yields_zero() -> None:
    """SPEC: 'aislado → 0'."""
    pillar = score_smart_money("MSFT", [_buy("A", days_ago=20)], NOW)

    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.score == 0.0
    assert pillar.score == pytest.approx(0.0)


def test_no_activity_yields_zero() -> None:
    pillar = score_smart_money("MSFT", [], NOW)
    assert pillar.score == pytest.approx(0.0)
    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.metadata["transactions_in_window"] == 0


def test_single_seller_yields_minus_one() -> None:
    """SPEC: 'selling → -1 o -2' — single seller → -1."""
    pillar = score_smart_money("MSFT", [_sell("A", days_ago=10)], NOW)

    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.score == -1.0
    assert pillar.score == pytest.approx(-0.40)


def test_cluster_selling_yields_minus_two() -> None:
    """2+ distinct sellers, no buyers → mirror of cluster buying → -2."""
    pillar = score_smart_money("MSFT", [_sell("A", days_ago=10), _sell("B", days_ago=30)], NOW)

    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.score == -2.0
    assert pillar.score == pytest.approx(-0.80)


# ===== Window edges =====


def test_transactions_older_than_90d_are_ignored() -> None:
    txns = [
        _buy("A", days_ago=10),
        _buy("B", days_ago=91),  # outside window
        _buy("C", days_ago=120),  # outside window
    ]
    pillar = score_smart_money("MSFT", txns, NOW)
    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.metadata["distinct_buyers"] == 1
    assert insider.score == 0.0  # isolated


def test_transaction_exactly_at_lookback_boundary_is_included() -> None:
    txns = [_buy("A", days_ago=90), _buy("B", days_ago=89)]
    pillar = score_smart_money("MSFT", txns, NOW)
    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.metadata["distinct_buyers"] == 2
    assert insider.score == 1.0


def test_distinct_count_uses_insider_name_not_transaction_count() -> None:
    """Same insider buying 5 times in 90d still counts as 1 distinct buyer."""
    txns = [_buy("A", days_ago=d) for d in (5, 15, 25, 50, 80)]
    pillar = score_smart_money("MSFT", txns, NOW)
    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.metadata["distinct_buyers"] == 1
    assert insider.metadata["transactions_in_window"] == 5
    assert insider.score == 0.0


# ===== Mixed activity =====


def test_buyers_dominate_when_both_buyers_and_sellers_present() -> None:
    """3 buyers + 1 seller → still +2 (buys don't net out with sells at signal level)."""
    txns = [
        _buy("A", days_ago=10),
        _buy("B", days_ago=20),
        _buy("C", days_ago=30),
        _sell("D", days_ago=40),
    ]
    pillar = score_smart_money("MSFT", txns, NOW)
    insider = next(s for s in pillar.signals if s.name == "insider_cluster_buying")
    assert insider.score == 2.0


# ===== Placeholder signals =====


def test_three_placeholder_signals_are_neutral_and_flagged() -> None:
    pillar = score_smart_money("MSFT", [], NOW)

    placeholders = [s for s in pillar.signals if s.name != "insider_cluster_buying"]
    assert len(placeholders) == 3
    assert {s.name for s in placeholders} == {
        "13f_top_funds_delta",
        "13d_13g_filings",
        "congressional_buys",
    }
    for s in placeholders:
        assert s.score == 0.0
        assert s.metadata.get("pending") is True


def test_pillar_has_four_signals_with_correct_weights() -> None:
    pillar = score_smart_money("MSFT", [], NOW)
    assert len(pillar.signals) == 4

    weights_by_name = {s.name: s.weight for s in pillar.signals}
    assert weights_by_name == {
        "insider_cluster_buying": 0.40,
        "13f_top_funds_delta": 0.35,
        "13d_13g_filings": 0.15,
        "congressional_buys": 0.10,
    }


# ===== 13d_13g_filings signal (SEC EDGAR) =====


def _sec_result(*forms: str, unmapped: bool = False) -> Sec13DResult:
    filings = [
        Sec13DFiling(form=f, filing_date=date(2026, 5, 1), accession=f"acc-{i}")
        for i, f in enumerate(forms)
    ]
    return Sec13DResult(ticker="MSFT", cik="0000789019", filings=filings, unmapped=unmapped)


@pytest.mark.parametrize(
    "forms,expected",
    [
        ((FORM_13D,), 2.0),  # new activist stake
        ((FORM_13G,), 1.0),  # new passive >5% holder
        ((FORM_13G, FORM_13D), 2.0),  # 13D dominates
        ((FORM_13D_A,), 0.5),  # amendment only
        ((FORM_13G_A,), 0.5),
        ((), 0.0),  # empty (mapped, no recent filings)
    ],
)
def test_13d_13g_signal_scores(forms: tuple[str, ...], expected: float) -> None:
    pillar = score_smart_money("MSFT", [], NOW, _sec_result(*forms))
    sig = next(s for s in pillar.signals if s.name == "13d_13g_filings")
    assert sig.score == expected
    assert sig.metadata.get("pending") is None  # real data → not a placeholder
    assert sig.value == float(len(forms))


def test_13d_13g_signal_pending_when_no_sec_data() -> None:
    pillar = score_smart_money("MSFT", [], NOW, None)
    sig = next(s for s in pillar.signals if s.name == "13d_13g_filings")
    assert sig.score == 0.0
    assert sig.metadata.get("pending") is True


def test_13d_13g_signal_unmapped_ticker_is_neutral_with_flag() -> None:
    pillar = score_smart_money("MSFT", [], NOW, _sec_result(unmapped=True))
    sig = next(s for s in pillar.signals if s.name == "13d_13g_filings")
    assert sig.score == 0.0
    assert sig.metadata.get("missing_data") is True


def test_13d_13g_lifts_pillar_score_above_insider_only() -> None:
    """A new SC 13D adds its weighted contribution on top of insider buying."""
    insider_only = score_smart_money("MSFT", [], NOW, None)
    with_13d = score_smart_money("MSFT", [], NOW, _sec_result(FORM_13D))
    # 13D scores +2 at weight 0.15 → +0.30 to the pillar.
    assert with_13d.score == pytest.approx(insider_only.score + 2.0 * 0.15, rel=1e-6)


# ===== Model validation =====


def test_insider_transaction_requires_core_fields() -> None:
    """`transaction_type` is `str` now (OpenInsider compact codes), so any
    string is valid at the schema level — semantic validity is the parser's
    job. We still validate that the core fields are required.
    """
    with pytest.raises(ValueError):
        InsiderTransaction(  # type: ignore[call-arg]
            insider_name="A",
            role="X",
            transaction_type="P",
            # missing ticker, filing_date, date, shares, price, value_usd
        )


# =====================================================================
# earnings_momentum pillar (SPEC §6)
# =====================================================================


def _eps_trend(current: float | None, ago_90: float | None) -> EpsTrend:
    return EpsTrend(
        ticker="MSFT",
        current_q_estimate=current,
        current_q_estimate_90d_ago=ago_90,
    )


def _earnings_history(surprises_newest_first: list[float | None]) -> EarningsHistory:
    quarters = [
        EarningsSurprise(
            quarter_date=date(2026, 1, 25) - timedelta(days=90 * i),
            eps_actual=1.0,
            eps_estimate=1.0,
            surprise_pct=sp,
        )
        for i, sp in enumerate(surprises_newest_first)
    ]
    return EarningsHistory(ticker="MSFT", quarters=quarters)


def _quarterly_revenue(values_newest_first: list[float]) -> QuarterlyRevenue:
    quarters = [
        (date(2026, 1, 31) - timedelta(days=90 * i), v) for i, v in enumerate(values_newest_first)
    ]
    return QuarterlyRevenue(ticker="MSFT", quarters=quarters)


# ----- Invariants -----


def test_earnings_momentum_weights_sum_to_one() -> None:
    assert sum(EARNINGS_MOMENTUM_WEIGHTS.values()) == pytest.approx(1.0)


def test_earnings_momentum_pillar_weight_is_30pct() -> None:
    assert EARNINGS_MOMENTUM_PILLAR_WEIGHT == 0.30


def test_earnings_momentum_has_three_signals() -> None:
    trend = _eps_trend(1.50, 1.50)
    hist = _earnings_history([0.0])
    rev = _quarterly_revenue([100.0, 99.0, 98.0, 97.0, 95.0])
    pillar = score_earnings_momentum("MSFT", trend, hist, rev, NOW)
    names = {s.name for s in pillar.signals}
    assert names == {
        "eps_revisions_pct_90d",
        "earnings_surprise_last_q",
        "sales_growth_yoy",
    }


# ----- ETF shortcut -----


def test_etf_ticker_returns_skipped_pillar() -> None:
    """SPY/XLE skip earnings entirely → score=0, weight=0, reason in metadata."""
    pillar = score_earnings_momentum(
        "SPY",
        _eps_trend(None, None),
        EarningsHistory(ticker="SPY", quarters=[]),
        QuarterlyRevenue(ticker="SPY", quarters=[]),
        NOW,
    )
    assert isinstance(pillar, PillarScore)
    assert pillar.pillar == "earnings_momentum"
    assert pillar.score == 0.0
    assert pillar.weight == 0.0
    assert pillar.signals == []
    assert pillar.metadata.get("skipped") is True
    assert "ETF" in pillar.metadata.get("reason", "")


def test_xle_also_skipped_lowercase_ok() -> None:
    pillar = score_earnings_momentum(
        "xle",
        _eps_trend(None, None),
        EarningsHistory(ticker="xle", quarters=[]),
        QuarterlyRevenue(ticker="xle", quarters=[]),
        NOW,
    )
    assert pillar.metadata.get("skipped") is True


# ----- eps_revisions_pct_90d -----


def test_eps_revisions_strong_upward_yields_plus_two() -> None:
    """+10% consensus revision in 90d → strong upward → +2."""
    trend = _eps_trend(current=1.65, ago_90=1.50)  # +10%
    pillar = score_earnings_momentum(
        "MSFT", trend, _earnings_history([]), _quarterly_revenue([]), NOW
    )
    signal = next(s for s in pillar.signals if s.name == "eps_revisions_pct_90d")
    assert signal.score == 2.0


def test_eps_revisions_mild_upward_yields_plus_one() -> None:
    trend = _eps_trend(current=1.545, ago_90=1.50)  # +3%
    pillar = score_earnings_momentum(
        "MSFT", trend, _earnings_history([]), _quarterly_revenue([]), NOW
    )
    signal = next(s for s in pillar.signals if s.name == "eps_revisions_pct_90d")
    assert signal.score == 1.0


def test_eps_revisions_flat_yields_zero() -> None:
    trend = _eps_trend(current=1.51, ago_90=1.50)  # +0.67%
    pillar = score_earnings_momentum(
        "MSFT", trend, _earnings_history([]), _quarterly_revenue([]), NOW
    )
    signal = next(s for s in pillar.signals if s.name == "eps_revisions_pct_90d")
    assert signal.score == 0.0


def test_eps_revisions_mild_downward_yields_minus_one() -> None:
    trend = _eps_trend(current=1.455, ago_90=1.50)  # -3%
    pillar = score_earnings_momentum(
        "MSFT", trend, _earnings_history([]), _quarterly_revenue([]), NOW
    )
    signal = next(s for s in pillar.signals if s.name == "eps_revisions_pct_90d")
    assert signal.score == -1.0


def test_eps_revisions_strong_downward_yields_minus_two() -> None:
    trend = _eps_trend(current=1.35, ago_90=1.50)  # -10%
    pillar = score_earnings_momentum(
        "MSFT", trend, _earnings_history([]), _quarterly_revenue([]), NOW
    )
    signal = next(s for s in pillar.signals if s.name == "eps_revisions_pct_90d")
    assert signal.score == -2.0


def test_eps_revisions_missing_data_yields_neutral_with_flag() -> None:
    """yfinance returned empty / no 0q row → score=0 + metadata explaining."""
    trend = _eps_trend(current=None, ago_90=None)
    pillar = score_earnings_momentum(
        "NU", trend, _earnings_history([]), _quarterly_revenue([]), NOW
    )
    signal = next(s for s in pillar.signals if s.name == "eps_revisions_pct_90d")
    assert signal.score == 0.0
    assert signal.metadata.get("missing_data") is True


# ----- earnings_surprise_last_q -----


def test_surprise_big_beat_yields_plus_two() -> None:
    """SPEC: 'Beat >5% Y guidance raised → +2'. yfinance has no guidance flag,
    so we simplify to beat magnitude per the user's fallback."""
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([10.0]),
        _quarterly_revenue([]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "earnings_surprise_last_q")
    assert signal.score == 2.0


def test_surprise_small_beat_yields_plus_one() -> None:
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([2.5]),
        _quarterly_revenue([]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "earnings_surprise_last_q")
    assert signal.score == 1.0


def test_surprise_inline_yields_zero() -> None:
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([0.2]),
        _quarterly_revenue([]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "earnings_surprise_last_q")
    assert signal.score == 0.0


def test_surprise_small_miss_yields_minus_one() -> None:
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([-3.2]),
        _quarterly_revenue([]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "earnings_surprise_last_q")
    assert signal.score == -1.0


def test_surprise_big_miss_yields_minus_two() -> None:
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([-8.0]),
        _quarterly_revenue([]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "earnings_surprise_last_q")
    assert signal.score == -2.0


def test_surprise_no_history_yields_neutral_with_flag() -> None:
    pillar = score_earnings_momentum(
        "NU",
        _eps_trend(1.5, 1.5),
        EarningsHistory(ticker="NU", quarters=[]),
        _quarterly_revenue([]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "earnings_surprise_last_q")
    assert signal.score == 0.0
    assert signal.metadata.get("missing_data") is True


# ----- sales_growth_yoy -----


def test_sales_growth_strong_yields_plus_two() -> None:
    """Q0 100, Q-4 80 → +25% YoY → +2."""
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([]),
        _quarterly_revenue([100, 95, 90, 85, 80]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "sales_growth_yoy")
    assert signal.score == 2.0


def test_sales_growth_moderate_yields_plus_one() -> None:
    """Q0 100, Q-4 87 → +15% → +1."""
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([]),
        _quarterly_revenue([100, 95, 92, 90, 87]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "sales_growth_yoy")
    assert signal.score == 1.0


def test_sales_growth_low_yields_zero() -> None:
    """Q0 100, Q-4 95 → +5.3% → 0."""
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([]),
        _quarterly_revenue([100, 99, 98, 97, 95]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "sales_growth_yoy")
    assert signal.score == 0.0


def test_sales_growth_mild_decline_yields_minus_one() -> None:
    """Q0 95, Q-4 100 → -5% → -1."""
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([]),
        _quarterly_revenue([95, 96, 97, 98, 100]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "sales_growth_yoy")
    assert signal.score == -1.0


def test_sales_growth_strong_decline_yields_minus_two() -> None:
    """Q0 80, Q-4 100 → -20% → -2."""
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([]),
        _quarterly_revenue([80, 85, 90, 95, 100]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "sales_growth_yoy")
    assert signal.score == -2.0


def test_sales_growth_insufficient_history_yields_neutral_with_flag() -> None:
    """NU IPO 2021 → fewer than 5 quarters → score=0 + flag."""
    pillar = score_earnings_momentum(
        "NU",
        _eps_trend(1.5, 1.5),
        _earnings_history([]),
        _quarterly_revenue([100, 95]),
        NOW,
    )
    signal = next(s for s in pillar.signals if s.name == "sales_growth_yoy")
    assert signal.score == 0.0
    assert signal.metadata.get("missing_data") is True


# ----- Aggregation -----


def test_pillar_aggregates_three_signals_with_correct_weights() -> None:
    """+2 EPS rev (0.50) + +2 surprise (0.30) + +2 YoY (0.20) = +2.0 pillar."""
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.65, 1.50),  # +10% → +2
        _earnings_history([10.0]),  # beat 10% → +2
        _quarterly_revenue([100, 95, 90, 85, 80]),  # +25% YoY → +2
        NOW,
    )
    assert pillar.score == pytest.approx(2.0)
    assert pillar.weight == 0.30


def test_pillar_score_clamped_to_minus_two_max() -> None:
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.35, 1.50),  # -10% → -2
        _earnings_history([-10.0]),  # miss 10% → -2
        _quarterly_revenue([80, 85, 90, 95, 100]),  # -20% → -2
        NOW,
    )
    assert pillar.score == pytest.approx(-2.0)


def test_signal_weights_by_name_match_spec() -> None:
    pillar = score_earnings_momentum(
        "MSFT",
        _eps_trend(1.5, 1.5),
        _earnings_history([0.0]),
        _quarterly_revenue([100, 99, 98, 97, 95]),
        NOW,
    )
    weights_by_name = {s.name: s.weight for s in pillar.signals}
    assert weights_by_name == {
        "eps_revisions_pct_90d": 0.50,
        "earnings_surprise_last_q": 0.30,
        "sales_growth_yoy": 0.20,
    }
