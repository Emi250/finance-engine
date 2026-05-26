"""Post-LLM validators for AI-layer outputs (SPEC §9).

The Timing Advisor (Gemini) is constrained by prompt but is not trusted —
every output goes through `validate_timing_plan` before being attached to a
`Decision`. The validator enforces hard constraints in code rather than
relying on the model to honor them:

- HOLD / TRIM / SELL / STRONG_SELL → `timing_advice` is forced to
  `defer_review` and `entries` is cleared.
- Sum of `entries[*].pct_of_target` outside [75, 125] → normalized to 100%.
- `stop_loss_pct` outside [-25, -8] → clamped to bounds.

Each override is returned as a human-readable string for the audit chain
(persisted into `Decision.claude_overrides`).
"""

from __future__ import annotations

import structlog

from src.scoring.base import ActionType, Decision, TimingPlan

logger = structlog.get_logger(__name__)


STOP_LOSS_MIN: float = -25.0  # widest acceptable stop loss
STOP_LOSS_MAX: float = -8.0  # tightest acceptable stop loss
ENTRIES_SUM_MIN: float = 75.0
ENTRIES_SUM_MAX: float = 125.0


def validate_timing_plan(
    plan: TimingPlan,
    decision: Decision,
    watchlist: set[str],  # noqa: ARG001 — reserved for future ticker validation (SPEC §9)
) -> tuple[TimingPlan, list[str]]:
    """Validate a Gemini-produced `TimingPlan` against scoring constraints.

    Returns `(validated_plan, overrides)`. The plan is mutated in-place; the
    list contains one human-readable override message per violated rule.
    """
    overrides: list[str] = []

    # 1. Negative action → no active timing plan (SPEC §9 rule 1)
    if (
        decision.action
        in (
            ActionType.HOLD,
            ActionType.TRIM,
            ActionType.SELL,
            ActionType.STRONG_SELL,
        )
        and plan.timing_advice != "defer_review"
    ):
        overrides.append(f"Forzado a defer_review (action={decision.action.value})")
        plan.timing_advice = "defer_review"
        plan.entries = []

    # 2. Entries sum within [75, 125]; otherwise normalize to 100%
    total_pct = sum(e.pct_of_target for e in plan.entries)
    if plan.entries and not ENTRIES_SUM_MIN <= total_pct <= ENTRIES_SUM_MAX:
        overrides.append(f"Entries sum {total_pct:.1f}% fuera de rango, normalizado a 100%")
        if total_pct > 0:
            factor = 100.0 / total_pct
            for e in plan.entries:
                e.pct_of_target *= factor
        else:
            for e in plan.entries:
                e.pct_of_target = 0.0

    # 3. Stop loss within [-25, -8]
    if plan.stop_loss_pct is not None:
        if plan.stop_loss_pct < STOP_LOSS_MIN:
            overrides.append(f"Stop loss {plan.stop_loss_pct}% < {STOP_LOSS_MIN}%, clampeado")
            plan.stop_loss_pct = STOP_LOSS_MIN
        elif plan.stop_loss_pct > STOP_LOSS_MAX:
            overrides.append(f"Stop loss {plan.stop_loss_pct}% > {STOP_LOSS_MAX}%, clampeado")
            plan.stop_loss_pct = STOP_LOSS_MAX

    if overrides:
        logger.warning(
            "llm_timing_overrides",
            ticker=decision.ticker,
            action=decision.action.value,
            overrides=overrides,
        )

    return plan, overrides
