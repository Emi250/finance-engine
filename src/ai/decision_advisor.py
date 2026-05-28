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

from textwrap import dedent

import structlog

from src.ai.client import GeminiClient
from src.ai.prompts.synthesis import SYNTHESIS_SYSTEM_PROMPT, format_decision_context
from src.config import settings
from src.scoring.base import Decision, LayerScore

logger = structlog.get_logger(__name__)

# SPEC §9: synthesis runs cool — 0.3 for consistency. The token cap
# accommodates Gemini 2.5 Pro's internal thinking budget (which counts
# against `max_output_tokens`): SPEC originally allowed 1500 for visible
# text, we now allocate ~3000 for thinking + 1500 for output.
SYNTHESIS_TEMPERATURE: float = 0.3
SYNTHESIS_MAX_OUTPUT_TOKENS: int = 4500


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


__all__ = [
    "SYNTHESIS_MAX_OUTPUT_TOKENS",
    "SYNTHESIS_TEMPERATURE",
    "format_macro_only_context",
    "synthesize_full_decision",
    "synthesize_macro_regime",
]
