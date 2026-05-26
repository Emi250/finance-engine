"""Unit tests for src/scoring/layer2_selection.py — smart_money pillar."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from src.scoring.base import PillarScore
from src.scoring.layer2_selection import (
    INSIDER_LOOKBACK_DAYS,
    SMART_MONEY_PILLAR_WEIGHT,
    SMART_MONEY_WEIGHTS,
    InsiderTransaction,
    score_smart_money,
)

NOW = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)
TODAY = NOW.date()


def _buy(name: str, days_ago: int, *, value: float = 50_000.0) -> InsiderTransaction:
    return InsiderTransaction(
        insider_name=name,
        role="Director",
        transaction_type="buy",
        transaction_date=TODAY - timedelta(days=days_ago),
        shares=100,
        price=value / 100,
        value=value,
    )


def _sell(name: str, days_ago: int, *, value: float = 50_000.0) -> InsiderTransaction:
    return InsiderTransaction(
        insider_name=name,
        role="Officer",
        transaction_type="sell",
        transaction_date=TODAY - timedelta(days=days_ago),
        shares=100,
        price=value / 100,
        value=value,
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


# ===== Model validation =====


def test_insider_transaction_rejects_invalid_type() -> None:
    with pytest.raises(ValueError):
        InsiderTransaction(
            insider_name="A",
            role="X",
            transaction_type="hodl",  # type: ignore[arg-type]
            transaction_date=date(2026, 1, 1),
            shares=1,
            price=1.0,
            value=1.0,
        )
