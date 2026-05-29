"""High-level Gemini operations that bridge scoring outputs to LLM reasoning.

This is the orchestration layer between deterministic scoring (Layers 1-3) and
the Gemini wrapper in `src/ai/client.py`. Functions here do not call the SDK
directly — they build prompt contexts, delegate to `GeminiClient`, and let the
client handle retries / logging.

Public surface (sprint 2, macro only):

- `synthesize_macro_regime(layer1)` — reasoning markdown for Layer 1 only.
- `format_macro_only_context(layer1)` — pure formatter, mirrors the structure
  of `format_decision_context` but consumes a single `LayerScore`.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from textwrap import dedent
from typing import Any

import structlog
from google.genai import types

from src.ai.client import GeminiClient
from src.ai.prompts.synthesis import SYNTHESIS_SYSTEM_PROMPT, format_decision_context
from src.ai.prompts.timing_advisor import (
    TIMING_ADVISOR_SYSTEM_PROMPT,
    TIMING_PLAN_FUNCTION,
    format_timing_context,
)
from src.ai.schemas import MarketContext, TimingPortfolioView
from src.ai.validators import validate_timing_plan
from src.config import settings
from src.models.portfolio import Portfolio
from src.scoring.base import BUY_FAMILY, Decision, LayerScore, TimingPlan

logger = structlog.get_logger(__name__)

# SPEC §9: synthesis runs cool — 0.3 for consistency. The token cap
# accommodates Gemini 2.5 Pro's internal thinking budget (which counts
# against `max_output_tokens`): SPEC originally allowed 1500 for visible
# text, we now allocate ~3000 for thinking + 1500 for output.
SYNTHESIS_TEMPERATURE: float = 0.3
SYNTHESIS_MAX_OUTPUT_TOKENS: int = 4500

# SPEC §9: timing advisor runs slightly warmer (0.4) for bounded tactical
# creativity. Same generous token budget to cover Gemini's thinking tokens
# plus the structured function-call output.
TIMING_TEMPERATURE: float = 0.4
TIMING_MAX_OUTPUT_TOKENS: int = 4500


def format_macro_only_context(layer1: LayerScore) -> str:
    """Format the Layer 1 score as a synthesis-prompt user message.

    There is no `Decision` here — only the macro regime — so the rendered
    context drops ticker/action/position fields and keeps just the layer and
    pillar breakdown plus the regime classification. The format_lock in the
    system prompt still applies (the model must produce the same four
    sections).
    """
    pillars_text = "\n".join(
        f"  - {p.pillar}: {p.score:+.2f} (peso {p.weight:.0%})" for p in layer1.pillars
    )
    signals_text = "\n".join(
        f"    {s.name}: score={s.score:+.2f} valor={s.value} (peso {s.weight:.0%})"
        for p in layer1.pillars
        for s in p.signals
    )
    regime_line = f"<regime>{layer1.regime}</regime>\n" if layer1.regime else ""

    return dedent(
        f"""
        <scope>macro_only</scope>
        <layer>macro</layer>
        <layer_score>{layer1.score:+.2f}</layer_score>
        <layer_weight>{layer1.weight:.0%}</layer_weight>
        {regime_line}
        <pillars>
        {pillars_text}
        </pillars>

        <signals>
        {signals_text}
        </signals>

        Generá una síntesis del régimen macro actual siguiendo el FORMAT LOCK
        exacto del system prompt. Como solo tenemos Layer 1 (no hay decisión
        sobre un ticker específico), enfocá la "Tesis principal" en qué está
        diciendo el régimen y "Lo que más pesa" en las señales macro más
        cargadas. Omití referencias a tickers o acciones.
        """
    ).strip()


async def synthesize_macro_regime(
    layer1: LayerScore,
    client: GeminiClient | None = None,
) -> str:
    """Generate markdown reasoning for the current macro regime using Gemini.

    Uses `SYNTHESIS_SYSTEM_PROMPT` with `gemini-2.5-pro` (configurable via
    `GEMINI_MODEL_REASONING`) at temperature 0.3. The token usage of the call
    is logged by `GeminiClient` (`ai_call_ok`); we also emit a higher-level
    `synthesis_macro_done` log for callers that filter by component.
    """
    gem = client or GeminiClient()
    log = logger.bind(component="decision_advisor", op="synthesize_macro_regime")

    user_prompt = format_macro_only_context(layer1)
    log.info(
        "synthesis_macro_start",
        layer_score=layer1.score,
        regime=layer1.regime,
        pillars=len(layer1.pillars),
    )

    text = await gem.generate_text(
        model=settings.gemini_model_reasoning,
        system=SYNTHESIS_SYSTEM_PROMPT,
        prompt=user_prompt,
        temperature=SYNTHESIS_TEMPERATURE,
        max_output_tokens=SYNTHESIS_MAX_OUTPUT_TOKENS,
    )

    log.info(
        "synthesis_macro_done",
        model=settings.gemini_model_reasoning,
        chars=len(text),
    )
    return text


async def synthesize_full_decision(
    decision: Decision,
    raw_signals: dict[str, object],
    client: GeminiClient | None = None,
) -> str:
    """Generate markdown reasoning for a full per-ticker `Decision`.

    Uses the canonical `format_decision_context` (SPEC §9) — the same prompt
    template documented in the synthesis system message — so the model sees
    layers + raw signals in the shape it was tuned for.

    Same temperature / token budget as `synthesize_macro_regime`. Gemini
    only narrates; it never modifies the deterministic action or position.
    """
    gem = client or GeminiClient()
    log = logger.bind(component="decision_advisor", op="synthesize_full_decision")

    user_prompt = format_decision_context(decision, raw_signals)
    log.info(
        "synthesis_full_start",
        ticker=decision.ticker,
        action=decision.action.value,
        total_score=decision.total_score,
        raw_signals_keys=len(raw_signals),
    )

    text = await gem.generate_text(
        model=settings.gemini_model_reasoning,
        system=SYNTHESIS_SYSTEM_PROMPT,
        prompt=user_prompt,
        temperature=SYNTHESIS_TEMPERATURE,
        max_output_tokens=SYNTHESIS_MAX_OUTPUT_TOKENS,
    )

    log.info(
        "synthesis_full_done",
        ticker=decision.ticker,
        model=settings.gemini_model_reasoning,
        chars=len(text),
    )
    return text


# =====================================================================
# Tactical Timing Advisor (SPEC §9 Mode 2)
# =====================================================================


def _opt_float(value: Any, *, positive: bool = False) -> float | None:
    """Coerce a raw_signals value to float, dropping non-numbers / non-positive."""
    if not isinstance(value, (int, float)):
        return None
    out = float(value)
    if positive and out <= 0:
        return None
    return out


def _sma_support_resistance(
    price: float, sma_50: float | None, sma_200: float | None
) -> tuple[list[float], list[float]]:
    """Derive support/resistance anchors from the daily SMAs (SPEC §7 proxy).

    Layer 3 scores price-vs-SMA50/SMA200 rather than detecting discrete swing
    levels, so we hand the Timing Advisor those same moving averages as
    dynamic support (below price) / resistance (above price). Without these the
    advisor defers for lack of an entry anchor. SMAs are a standard TA proxy
    for dynamic S/R; true swing-level detection is a future Layer 3 upgrade.
    """
    levels = [lvl for lvl in (sma_50, sma_200) if lvl is not None and lvl > 0]
    support = sorted((lvl for lvl in levels if lvl < price), reverse=True)
    resistance = sorted(lvl for lvl in levels if lvl > price)
    return support, resistance


def build_market_context(raw_signals: Mapping[str, Any]) -> MarketContext | None:
    """Shape the engine's `raw_signals` dict into a `MarketContext`.

    Returns `None` when `current_price` is absent or non-positive — without a
    price the Timing Advisor cannot place entries, so the caller skips the LLM
    call entirely. Optional technical fields degrade to `None` (the prompt
    falls back to `defer_review` when context is thin).

    `support_levels` / `resistance_levels` are derived from the daily SMA50 /
    SMA200 (the levels Layer 3 actually scores against) so the advisor has
    concrete entry anchors instead of deferring for lack of levels.

    `upcoming_events` is left empty for now: no calendar source is wired yet
    (SPEC §13 follow-up). The prompt handles the empty case explicitly.
    """
    price = _opt_float(raw_signals.get("current_price"), positive=True)
    if price is None:
        return None
    vix = _opt_float(raw_signals.get("macro_vix"))
    sma_50 = _opt_float(raw_signals.get("sma_50_daily"), positive=True)
    sma_200 = _opt_float(raw_signals.get("sma_200_daily"), positive=True)
    support, resistance = _sma_support_resistance(price, sma_50, sma_200)
    return MarketContext(
        current_price=price,
        sma_50=sma_50,
        sma_200=sma_200,
        support_levels=support,
        resistance_levels=resistance,
        rsi_weekly=_opt_float(raw_signals.get("rsi_weekly")),
        realized_vol_30d=_opt_float(raw_signals.get("realized_vol_30d_annualized")),
        vix=vix if vix is not None and vix >= 0 else 0.0,
    )


def build_timing_portfolio_view(
    portfolio: Portfolio,
    ticker: str,
    sector: str | None,
    prices: Mapping[str, float],
    *,
    days_since_last_alert: int | None = None,
) -> TimingPortfolioView:
    """Precompute the four ticker-specific portfolio numbers the prompt needs.

    Uses the engine's already-fetched `prices` map so position / sector / cash
    percentages are accurate; missing prices fall back to cost basis inside the
    `Portfolio` helpers.
    """
    price_map = dict(prices)
    return TimingPortfolioView(
        position_pct=portfolio.position_pct(ticker, price_map),
        cash_pct=portfolio.cash_pct(price_map),
        sector_pct=portfolio.sector_pct(sector, price_map) if sector else 0.0,
        days_since_last_alert=days_since_last_alert,
    )


def _parse_timing_plan(args: dict[str, Any]) -> TimingPlan:
    """Build a `TimingPlan` from Gemini's function-call args.

    Fills optional fields the schema doesn't force (`stop_loss_price`,
    `no_go_conditions`, `upcoming_events`) and stamps `generated_at` (the model
    is never asked for it). Nested `entries` dicts coerce to `EntryStep` via
    Pydantic.
    """
    payload = dict(args)
    payload.setdefault("stop_loss_price", None)
    payload.setdefault("stop_loss_pct", None)
    payload.setdefault("no_go_conditions", [])
    payload.setdefault("upcoming_events", [])
    payload["generated_at"] = datetime.now(UTC)
    return TimingPlan(**payload)


async def generate_timing_plan(
    decision: Decision,
    raw_signals: Mapping[str, Any],
    portfolio: Portfolio,
    prices: Mapping[str, float],
    sector: str | None,
    *,
    client: GeminiClient | None = None,
    watchlist: set[str] | None = None,
) -> tuple[TimingPlan | None, list[str]]:
    """Generate + validate a tactical `TimingPlan` for a BUY-family decision.

    Returns `(plan, overrides)`. `plan` is `None` (with `overrides=[]`) when the
    action is not in `BUY_FAMILY` or when no usable price context exists. The
    LLM call itself may raise (`AIClientError`, validation) — callers (the
    decision engine) wrap this in a try/except so a Gemini failure never blocks
    the deterministic decision.

    Signature matches the `TimingAdvisorFn` alias consumed by
    `src.scoring.decision_engine.compute_decision` so it can be injected
    directly (typically via `functools.partial` to bind `watchlist`).
    """
    if decision.action not in BUY_FAMILY:
        return None, []

    market_context = build_market_context(raw_signals)
    if market_context is None:
        logger.warning("timing_plan_skipped_no_price", ticker=decision.ticker)
        return None, []

    view = build_timing_portfolio_view(portfolio, decision.ticker, sector, prices)
    gem = client or GeminiClient()
    log = logger.bind(
        component="decision_advisor", op="generate_timing_plan", ticker=decision.ticker
    )

    func_decl = types.FunctionDeclaration(**TIMING_PLAN_FUNCTION)
    user_prompt = format_timing_context(decision, market_context, view)
    log.info("timing_plan_start", action=decision.action.value, price=market_context.current_price)

    args = await gem.generate_with_tool(
        model=settings.gemini_model_reasoning,
        system=TIMING_ADVISOR_SYSTEM_PROMPT,
        prompt=user_prompt,
        tool=func_decl,
        temperature=TIMING_TEMPERATURE,
        max_output_tokens=TIMING_MAX_OUTPUT_TOKENS,
    )

    raw_plan = _parse_timing_plan(args)
    plan, overrides = validate_timing_plan(raw_plan, decision, watchlist or set())
    log.info(
        "timing_plan_done",
        advice=plan.timing_advice,
        entries=len(plan.entries),
        overrides=len(overrides),
    )
    return plan, overrides


__all__ = [
    "SYNTHESIS_MAX_OUTPUT_TOKENS",
    "SYNTHESIS_TEMPERATURE",
    "TIMING_MAX_OUTPUT_TOKENS",
    "TIMING_TEMPERATURE",
    "build_market_context",
    "build_timing_portfolio_view",
    "format_macro_only_context",
    "generate_timing_plan",
    "synthesize_full_decision",
    "synthesize_macro_regime",
]
