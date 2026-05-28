"""Risk Management overlay — portfolio-aware (SPEC §11).

Runs **after** scoring, **before** alerts. Translates the deterministic
`Decision` (action + position_size_pct) into something *feasible against
the current portfolio*. The overlay can:

- Liquidate via stop-loss when a held position is down ≥ STOP_LOSS_PCT.
- Convert an "eliminated by filters" SELL into a HOLD when no position
  exists (don't sell what you don't own).
- Cap an incoming BUY to keep the per-name pct under MAX_POSITION_PCT.
- Veto a BUY entirely when the sector is already at MAX_SECTOR_PCT.
- Shrink (or veto) a BUY that would drop cash below MIN_CASH_PCT.

The rule order matters and is enforced by `apply_risk_overlay`. Every
firing produces a `RiskOverride` with the *original* and *new*
action/size, so the audit chain is reconstructible even when multiple
rules chain together.

Confidence-degradation (STRONG_BUY/STRONG_SELL → BUY/SELL when
`confidence < 0.5`) is preserved from the MVP and runs as rule 0.
"""

from __future__ import annotations

import structlog

from src.models.portfolio import Portfolio
from src.scoring.base import (
    BUY_FAMILY,
    ActionType,
    Decision,
    RiskLimits,
    RiskOverride,
)

logger = structlog.get_logger(__name__)

LOW_CONFIDENCE_THRESHOLD: float = 0.5


def _log_override(
    override: RiskOverride,
    *,
    ticker: str,
    position_pct_actual: float | None = None,
    sector_pct_actual: float | None = None,
    cash_pct_actual: float | None = None,
) -> None:
    logger.info(
        "risk_override_applied",
        ticker=ticker,
        rule=override.rule,
        original_action=override.original_action.value,
        new_action=override.new_action.value,
        original_position_size_pct=override.original_position_size_pct,
        new_position_size_pct=override.new_position_size_pct,
        position_pct_actual=position_pct_actual,
        sector_pct_actual=sector_pct_actual,
        cash_pct_actual=cash_pct_actual,
    )


def _rule_low_confidence(decision: Decision) -> RiskOverride | None:
    """Rule 0 — preserve the MVP behavior. Degrades STRONG_* when confidence is thin."""
    if decision.confidence >= LOW_CONFIDENCE_THRESHOLD:
        return None
    original_action: ActionType = decision.action
    original_size = decision.position_size_pct
    if decision.action == ActionType.STRONG_BUY:
        decision.action = ActionType.BUY
        decision.position_size_pct = min(decision.position_size_pct, 7.5)
        return RiskOverride(
            rule="low_confidence_degradation",
            original_action=original_action,
            new_action=decision.action,
            original_position_size_pct=original_size,
            new_position_size_pct=decision.position_size_pct,
            reason=(
                f"STRONG_BUY → BUY (confidence {decision.confidence:.2f} "
                f"< {LOW_CONFIDENCE_THRESHOLD:.2f})"
            ),
            metadata={"confidence": decision.confidence},
        )
    if decision.action == ActionType.STRONG_SELL:
        decision.action = ActionType.SELL
        decision.position_size_pct = max(decision.position_size_pct, -75.0)
        return RiskOverride(
            rule="low_confidence_degradation",
            original_action=original_action,
            new_action=decision.action,
            original_position_size_pct=original_size,
            new_position_size_pct=decision.position_size_pct,
            reason=(
                f"STRONG_SELL → SELL (confidence {decision.confidence:.2f} "
                f"< {LOW_CONFIDENCE_THRESHOLD:.2f})"
            ),
            metadata={"confidence": decision.confidence},
        )
    return None


def _rule_stop_loss(
    decision: Decision,
    portfolio: Portfolio,
    current_price: float,
    ticker: str,
    prices: dict[str, float],
    limits: RiskLimits,
) -> RiskOverride | None:
    """Rule 1 — liquidate when a held position is down ≥ STOP_LOSS_PCT.

    Boundary is *inclusive*: -15.0% exact triggers a sell. Uses the
    position's `cost_basis` as anchor (trailing from entry, not from
    high-water-mark — MVP behavior). Overrides ANY upstream action,
    including STRONG_BUY from the model."""
    pos = portfolio.positions.get(ticker)
    if pos is None or current_price <= 0:
        return None
    drawdown_pct = (current_price - pos.cost_basis) / pos.cost_basis * 100.0
    if drawdown_pct > limits.STOP_LOSS_PCT:
        return None  # boundary inclusive: -15.0 fires, -14.99 does not
    original_action = decision.action
    original_size = decision.position_size_pct
    liquidation_pct = -portfolio.position_pct(ticker, prices)
    decision.action = ActionType.SELL
    decision.position_size_pct = liquidation_pct
    override = RiskOverride(
        rule="stop_loss_triggered",
        original_action=original_action,
        new_action=decision.action,
        original_position_size_pct=original_size,
        new_position_size_pct=decision.position_size_pct,
        reason=(
            f"Stop-loss: precio {current_price:.2f} vs cost_basis {pos.cost_basis:.2f} "
            f"({drawdown_pct:+.2f}% ≤ {limits.STOP_LOSS_PCT:.2f}%)"
        ),
        metadata={
            "current_price": current_price,
            "cost_basis": pos.cost_basis,
            "drawdown_pct": drawdown_pct,
        },
    )
    _log_override(override, ticker=ticker, position_pct_actual=-liquidation_pct)
    return override


def _rule_eliminated_with_position(
    decision: Decision,
    portfolio: Portfolio,
    ticker: str,
) -> RiskOverride | None:
    """Rule 2 — Layer 2 elimination semantics: SELL only if we hold it.

    Filter elimination is a deterministic 'this ticker fails quality
    checks' signal. If we own it, the default SELL stands. If we don't,
    'sell zero shares' is meaningless — degrade to HOLD to avoid noise
    in the audit chain."""
    if not decision.metadata.get("eliminated_by_filters"):
        return None
    has_position = ticker in portfolio.positions
    if has_position:
        return None  # SELL preliminar válido — no override
    original_action = decision.action
    original_size = decision.position_size_pct
    decision.action = ActionType.HOLD
    decision.position_size_pct = 0.0
    override = RiskOverride(
        rule="eliminated_with_position",
        original_action=original_action,
        new_action=decision.action,
        original_position_size_pct=original_size,
        new_position_size_pct=decision.position_size_pct,
        reason="Eliminado por filtros sin posición existente → HOLD (nada que vender)",
        metadata={"has_position": False},
    )
    _log_override(override, ticker=ticker)
    return override


def _rule_max_position(
    decision: Decision,
    portfolio: Portfolio,
    ticker: str,
    prices: dict[str, float],
    limits: RiskLimits,
) -> RiskOverride | None:
    """Rule 3 — cap the per-name % at MAX_POSITION_PCT.

    If the position is already at or above the cap → degrade to HOLD.
    Otherwise reduce `position_size_pct` so that current + increment ==
    cap exactly."""
    if decision.action not in BUY_FAMILY:
        return None
    current_pct = portfolio.position_pct(ticker, prices)
    original_action = decision.action
    original_size = decision.position_size_pct

    if current_pct >= limits.MAX_POSITION_PCT:
        decision.action = ActionType.HOLD
        decision.position_size_pct = 0.0
        override = RiskOverride(
            rule="max_position_pct",
            original_action=original_action,
            new_action=decision.action,
            original_position_size_pct=original_size,
            new_position_size_pct=decision.position_size_pct,
            reason=(
                f"Posición ya en {current_pct:.2f}% del portfolio "
                f"(≥ MAX_POSITION_PCT={limits.MAX_POSITION_PCT:.2f}%) → HOLD"
            ),
            metadata={"current_pct": current_pct, "limit_pct": limits.MAX_POSITION_PCT},
        )
        _log_override(override, ticker=ticker, position_pct_actual=current_pct)
        return override

    if current_pct + decision.position_size_pct > limits.MAX_POSITION_PCT:
        new_size = max(0.0, limits.MAX_POSITION_PCT - current_pct)
        decision.position_size_pct = new_size
        override = RiskOverride(
            rule="max_position_pct",
            original_action=original_action,
            new_action=decision.action,
            original_position_size_pct=original_size,
            new_position_size_pct=new_size,
            reason=(
                f"Tamaño reducido: posición actual {current_pct:.2f}% + propuesto "
                f"{original_size:.2f}% excedería {limits.MAX_POSITION_PCT:.2f}% → "
                f"{new_size:.2f}%"
            ),
            metadata={"current_pct": current_pct, "limit_pct": limits.MAX_POSITION_PCT},
        )
        _log_override(override, ticker=ticker, position_pct_actual=current_pct)
        return override

    return None


def _rule_max_sector(
    decision: Decision,
    portfolio: Portfolio,
    ticker: str,
    sector: str | None,
    prices: dict[str, float],
    limits: RiskLimits,
) -> RiskOverride | None:
    """Rule 4 — degrade to HOLD if a BUY would push the sector past MAX_SECTOR_PCT.

    Unlike `max_position_pct`, this rule does NOT shrink the size — it's
    binary. The intuition: if the sector is already saturated, adding
    even a tiny bit more increases concentration risk, and the user
    should rebalance first. If `sector is None`, skip the rule with a
    warning (data quality issue, not a portfolio issue)."""
    if decision.action not in BUY_FAMILY:
        return None
    if sector is None:
        logger.warning("sector_unknown_skipping_check", ticker=ticker)
        return None
    sector_pct = portfolio.sector_pct(sector, prices)
    if sector_pct + decision.position_size_pct <= limits.MAX_SECTOR_PCT:
        return None
    original_action = decision.action
    original_size = decision.position_size_pct
    decision.action = ActionType.HOLD
    decision.position_size_pct = 0.0
    override = RiskOverride(
        rule="max_sector_pct",
        original_action=original_action,
        new_action=decision.action,
        original_position_size_pct=original_size,
        new_position_size_pct=decision.position_size_pct,
        reason=(
            f"Sector {sector} ya en {sector_pct:.2f}% + propuesto "
            f"{original_size:.2f}% excedería {limits.MAX_SECTOR_PCT:.2f}% → HOLD"
        ),
        metadata={
            "sector": sector,
            "sector_pct": sector_pct,
            "limit_pct": limits.MAX_SECTOR_PCT,
        },
    )
    _log_override(override, ticker=ticker, sector_pct_actual=sector_pct)
    return override


def _rule_min_cash(
    decision: Decision,
    portfolio: Portfolio,
    ticker: str,
    prices: dict[str, float],
    limits: RiskLimits,
) -> RiskOverride | None:
    """Rule 5 — keep cash above MIN_CASH_PCT post-trade.

    Computes the dollar amount the proposed BUY would consume and
    checks whether the residual cash would breach the floor. If yes,
    shrinks the size to exactly hit the floor; if no room is left (less
    than 1% of the portfolio can be deployed) → HOLD."""
    if decision.action not in BUY_FAMILY:
        return None
    total = portfolio.total_value(prices)
    if total <= 0:
        return None
    buy_dollars = (decision.position_size_pct / 100.0) * total
    cash_post = portfolio.cash - buy_dollars
    cash_post_pct = cash_post / total * 100.0
    if cash_post_pct >= limits.MIN_CASH_PCT:
        return None

    original_action = decision.action
    original_size = decision.position_size_pct
    # Max we can deploy while keeping the floor:
    max_buy_dollars = portfolio.cash - total * (limits.MIN_CASH_PCT / 100.0)
    min_buy_dollars = total * 0.01  # 1% of portfolio

    if max_buy_dollars <= min_buy_dollars:
        decision.action = ActionType.HOLD
        decision.position_size_pct = 0.0
        override = RiskOverride(
            rule="min_cash_pct",
            original_action=original_action,
            new_action=decision.action,
            original_position_size_pct=original_size,
            new_position_size_pct=decision.position_size_pct,
            reason=(
                f"Cash insuficiente: floor MIN_CASH_PCT={limits.MIN_CASH_PCT:.2f}% no permite "
                f"ni 1% de compra → HOLD"
            ),
            metadata={
                "cash": portfolio.cash,
                "total_value": total,
                "max_buy_dollars": max_buy_dollars,
                "limit_pct": limits.MIN_CASH_PCT,
            },
        )
        _log_override(override, ticker=ticker, cash_pct_actual=portfolio.cash_pct(prices))
        return override

    new_size = max_buy_dollars / total * 100.0
    decision.position_size_pct = new_size
    override = RiskOverride(
        rule="min_cash_pct",
        original_action=original_action,
        new_action=decision.action,
        original_position_size_pct=original_size,
        new_position_size_pct=new_size,
        reason=(
            f"Tamaño reducido a {new_size:.2f}% para preservar cash floor "
            f"MIN_CASH_PCT={limits.MIN_CASH_PCT:.2f}% "
            f"(cash actual {portfolio.cash:.2f}, total {total:.2f})"
        ),
        metadata={
            "cash": portfolio.cash,
            "total_value": total,
            "max_buy_dollars": max_buy_dollars,
            "limit_pct": limits.MIN_CASH_PCT,
        },
    )
    _log_override(override, ticker=ticker, cash_pct_actual=portfolio.cash_pct(prices))
    return override


async def apply_risk_overlay(
    decision: Decision,
    portfolio: Portfolio,
    current_price: float,
    ticker: str,
    sector: str | None,
    prices: dict[str, float],
    limits: RiskLimits | None = None,
) -> tuple[Decision, list[RiskOverride]]:
    """Apply the SPEC §11 risk rules to `decision` in order.

    Returns the (mutated) decision together with an audit list of every
    rule that fired. Rules chain — e.g. a low-confidence STRONG_BUY can
    be capped by `max_position_pct` afterwards — and all the resulting
    overrides go into the list."""
    limits = limits or RiskLimits()
    overrides: list[RiskOverride] = []

    # Rule 0 — confidence degradation (MVP, preserved).
    if (ov := _rule_low_confidence(decision)) is not None:
        overrides.append(ov)
        _log_override(ov, ticker=ticker)

    # Rule 1 — stop loss (overrides everything else when held + drawdown).
    if (
        ov := _rule_stop_loss(decision, portfolio, current_price, ticker, prices, limits)
    ) is not None:
        overrides.append(ov)
        decision.risk_overrides = overrides
        return decision, overrides

    # Rule 2 — eliminated-with-position semantics.
    if (ov := _rule_eliminated_with_position(decision, portfolio, ticker)) is not None:
        overrides.append(ov)
        # No further rules — eliminated tickers already had their action set.
        decision.risk_overrides = overrides
        return decision, overrides

    # Rule 3 — max position % (only BUY-family).
    if (ov := _rule_max_position(decision, portfolio, ticker, prices, limits)) is not None:
        overrides.append(ov)

    # Rule 4 — max sector %.
    if (ov := _rule_max_sector(decision, portfolio, ticker, sector, prices, limits)) is not None:
        overrides.append(ov)

    # Rule 5 — min cash %.
    if (ov := _rule_min_cash(decision, portfolio, ticker, prices, limits)) is not None:
        overrides.append(ov)

    decision.risk_overrides = overrides

    if overrides:
        logger.info(
            "risk_overlay_done",
            ticker=ticker,
            n_overrides=len(overrides),
            final_action=decision.action.value,
            final_size_pct=decision.position_size_pct,
        )

    return decision, overrides


__all__ = ["LOW_CONFIDENCE_THRESHOLD", "apply_risk_overlay"]
