"""Unit tests for `src.outcomes.models` — enum + threshold table + metric shape."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from src.db.models import ActionType
from src.outcomes.models import (
    DecisionOutcome,
    OutcomeMetric,
    OutcomeWindow,
    hit_threshold_for_action,
)


def test_outcome_window_day_offsets() -> None:
    assert OutcomeWindow.D30.days == 30
    assert OutcomeWindow.D60.days == 60
    assert OutcomeWindow.D90.days == 90


@pytest.mark.parametrize(
    "action, expected",
    [
        (ActionType.STRONG_BUY, (0.01, "gt")),
        (ActionType.ACCUMULATE, (0.01, "gt")),
        (ActionType.BUY, (0.0, "gt")),
        (ActionType.HOLD, (0.0, "skip")),
        (ActionType.TRIM, (0.0, "lt")),
        (ActionType.SELL, (-0.01, "lt")),
        (ActionType.STRONG_SELL, (-0.01, "lt")),
    ],
)
def test_hit_threshold_for_each_action(action: ActionType, expected: tuple[float, str]) -> None:
    assert hit_threshold_for_action(action) == expected


def test_hit_threshold_hold_skip_marker() -> None:
    threshold, comparator = hit_threshold_for_action(ActionType.HOLD)
    assert comparator == "skip"
    # `threshold` is informational only when skipped — but should still be a float.
    assert isinstance(threshold, float)


def test_outcome_metric_defaults_pending() -> None:
    metric = OutcomeMetric(
        window=OutcomeWindow.D30,
        target_date=date(2026, 6, 30),
        hit_threshold_used=0.01,
    )
    assert metric.evaluated_at is None
    assert metric.price_at_target is None
    assert metric.actual_trading_date is None
    assert metric.return_pct is None
    assert metric.alpha_pct is None
    assert metric.hit is None


def test_outcome_metric_with_none_price_keeps_hit_none() -> None:
    """price=None (abandoned) → hit stays None even though evaluated_at is set."""
    metric = OutcomeMetric(
        window=OutcomeWindow.D90,
        target_date=date(2026, 1, 1),
        hit_threshold_used=0.01,
        evaluated_at=datetime(2026, 4, 5, tzinfo=UTC),
        price_at_target=None,
        return_pct=None,
        spy_return_pct=None,
        alpha_pct=None,
        hit=None,
    )
    assert metric.evaluated_at is not None
    assert metric.price_at_target is None
    assert metric.hit is None


def test_outcome_metric_positive_alpha_hit_true() -> None:
    metric = OutcomeMetric(
        window=OutcomeWindow.D30,
        target_date=date(2026, 6, 30),
        hit_threshold_used=0.01,
        evaluated_at=datetime(2026, 6, 30, tzinfo=UTC),
        actual_trading_date=date(2026, 6, 30),
        price_at_target=Decimal("110"),
        return_pct=0.10,
        spy_return_pct=0.02,
        alpha_pct=0.08,
        hit=True,
    )
    assert metric.alpha_pct == pytest.approx(0.08)
    assert metric.hit is True


def test_outcome_metric_negative_alpha_for_sell_hit() -> None:
    """SELL hits when alpha < -1%. -0.05 alpha qualifies."""
    metric = OutcomeMetric(
        window=OutcomeWindow.D60,
        target_date=date(2026, 7, 30),
        hit_threshold_used=-0.01,
        evaluated_at=datetime(2026, 7, 30, tzinfo=UTC),
        actual_trading_date=date(2026, 7, 30),
        price_at_target=Decimal("95"),
        return_pct=-0.05,
        spy_return_pct=0.0,
        alpha_pct=-0.05,
        hit=True,
    )
    assert metric.alpha_pct < metric.hit_threshold_used
    assert metric.hit is True


def test_outcome_metric_zero_alpha_buy_not_hit() -> None:
    """BUY threshold is alpha > 0 (strict). Zero alpha is NOT a hit."""
    metric = OutcomeMetric(
        window=OutcomeWindow.D30,
        target_date=date(2026, 6, 30),
        hit_threshold_used=0.0,
        evaluated_at=datetime(2026, 6, 30, tzinfo=UTC),
        actual_trading_date=date(2026, 6, 30),
        price_at_target=Decimal("100"),
        return_pct=0.0,
        spy_return_pct=0.0,
        alpha_pct=0.0,
        hit=False,
    )
    assert metric.hit is False


def test_decision_outcome_default_state_pending() -> None:
    outcome = DecisionOutcome(
        ticker="MSFT",
        decision_timestamp=datetime(2026, 4, 1, 12, tzinfo=UTC),
        entry_price=Decimal("400.50"),
        action_at_decision=ActionType.BUY,
        pre_overlay_action=ActionType.STRONG_BUY,
        pillar_scores_snapshot={"smart_money": 0.7, "valuation": -0.2},
        windows={
            OutcomeWindow.D30: OutcomeMetric(
                window=OutcomeWindow.D30,
                target_date=date(2026, 5, 1),
                hit_threshold_used=0.0,
            ),
            OutcomeWindow.D60: OutcomeMetric(
                window=OutcomeWindow.D60,
                target_date=date(2026, 5, 31),
                hit_threshold_used=0.0,
            ),
            OutcomeWindow.D90: OutcomeMetric(
                window=OutcomeWindow.D90,
                target_date=date(2026, 6, 30),
                hit_threshold_used=0.0,
            ),
        },
    )
    assert outcome.is_complete is False
    assert outcome.final_state == "pending"
    assert len(outcome.windows) == 3


def test_decision_outcome_serializes_roundtrip() -> None:
    outcome = DecisionOutcome(
        ticker="NVDA",
        decision_timestamp=datetime(2026, 3, 15, tzinfo=UTC),
        entry_price=Decimal("890.123456"),
        action_at_decision=ActionType.STRONG_BUY,
        pre_overlay_action=ActionType.STRONG_BUY,
        windows={
            OutcomeWindow.D30: OutcomeMetric(
                window=OutcomeWindow.D30,
                target_date=date(2026, 4, 14),
                hit_threshold_used=0.01,
            ),
            OutcomeWindow.D60: OutcomeMetric(
                window=OutcomeWindow.D60,
                target_date=date(2026, 5, 14),
                hit_threshold_used=0.01,
            ),
            OutcomeWindow.D90: OutcomeMetric(
                window=OutcomeWindow.D90,
                target_date=date(2026, 6, 13),
                hit_threshold_used=0.01,
            ),
        },
    )
    raw = outcome.model_dump_json()
    restored = DecisionOutcome.model_validate_json(raw)
    assert restored.entry_price == outcome.entry_price
    assert restored.action_at_decision == ActionType.STRONG_BUY
    assert restored.windows[OutcomeWindow.D90].target_date == date(2026, 6, 13)
