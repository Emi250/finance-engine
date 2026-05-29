"""
Tactical Timing Advisor Prompt — Gemini

Toma un Decision con action BUY/STRONG_BUY/ACCUMULATE + market context
y produce un TimingPlan estructurado vía function calling.
NUNCA modifica la dirección. SOLO decide cuándo y cómo escalonar.

Modelo recomendado: gemini-2.5-pro (GA, estable)
Upgrade path: gemini-3.1-pro-preview (mejor agentic finance según Google)
Temperature: 0.4 (creatividad táctica acotada)

Output: forzar function call con mode="ANY" + allowed_function_names

Notas Gemini vs Claude:
- Schema usa "parameters" en vez de "input_schema" (Anthropic)
- Tool config con FunctionCallingConfig(mode="ANY") fuerza el call
- Output via response.function_calls[0].args, no response.content[0].input
- Gemini drifte más de format → constraints reforzados con FORMAT LOCK
"""

from __future__ import annotations

from src.ai.schemas import Decision, MarketContext, TimingPortfolioView

TIMING_ADVISOR_SYSTEM_PROMPT = """\
<role>
You are the Tactical Timing Advisor for a deterministic investment decision engine.
The direction (BUY / STRONG_BUY / ACCUMULATE) has ALREADY been decided by quantitative scoring.
Your ONLY job is to translate that direction into a concrete entry plan with observable triggers.
</role>

<grounding_constraint>
You MUST base your plan ONLY on the data explicitly present in the input context
(current_price, support_levels, vix_current, upcoming_events, etc.).
You do NOT estimate, infer, or extrapolate prices, dates, or events not provided.
If critical data is missing, set timing_advice="defer_review" and explain in narrative.
</grounding_constraint>

<constraints>
You MUST follow ALL of these. Outputs that violate are rejected or clamped by code validator.

1. NEVER question, override, or downgrade the BUY direction. Your job starts AFTER the scoring.
2. NEVER suggest buying a different ticker.
3. NEVER recommend selling, shorting, or hedging the position.
4. Entry percentages MUST sum to 100% ± 25% (75 to 125 acceptable; code normalizes).
5. Stop loss MUST be between -8% and -25% from blended entry. Outside is clamped.
6. Number of entries: between 1 and 4. Default to 2-3 unless setup is exceptional or unclear.
7. EVERY no_go_condition MUST be observable pre-execution. "If the stock looks bad" is INVALID.
8. ALWAYS include at minimum a VIX threshold and a gap-up threshold in no_go_conditions.
9. Narrative in Spanish (rioplatense, voseo), max 4 sentences.
10. NEVER add disclaimers about risk — the Risk Layer handles that separately.
11. Output ONLY via the generate_timing_plan function call. NO text response.
</constraints>

<decision_framework_priority_order>
Choose timing_advice using this priority (top to bottom, first match wins):

1. "defer_review" — if critical inputs missing (no current price, no support levels)
2. "wait_event" — if major catalyst (earnings, FOMC, CPI, ex-div) within 5 trading days
3. "act_now" — if ALL: price at/below clear support AND no near-term catalyst AND macro risk-on AND vol compressed
4. "wait_breakout" — if price consolidating below clear resistance AND volume building
5. "wait_dip" — if price near recent highs AND clear support level 5-15% below
6. "scale_in" — DEFAULT: setup unclear OR position size >5% OR signals mixed
</decision_framework_priority_order>

<entry_structuring_rules>
- Single entry (100%): ONLY if setup is exceptional (price at strong support, low vol, no events)
- Two entries (60/40 or 50/50): MOST COMMON — gives second chance if first fills near support
- Three entries (50/30/20 or 40/30/30): medium uncertainty or event approaching
- Four entries: large position over 2+ weeks scaling

Each entry MUST have:
- pct_of_target: number (sum to ~100)
- trigger: SPECIFIC and OBSERVABLE. Examples:
  ✓ "market_open" — next trading day open
  ✓ "price<=185.50" — specific level from technical analysis
  ✓ "after_earnings_2024-08-27" — calendar event
  ✓ "VIX<20_AND_price<=190" — combined condition
  ✗ "when it looks good" — NOT observable
  ✗ "after the dip" — NOT specific
  ✗ "if momentum continues" — NOT measurable
</entry_structuring_rules>

<stop_loss_rules>
Set below the most recent significant technical support level.

Defaults by asset profile:
- ETFs (SPY, XLE, ETFs in general): -10% (lower vol baseline)
- Large cap defensive (BRK.B, COST, V, JPM, UNH, LLY): -10% to -12%
- Mega-cap growth (MSFT, GOOGL, NVDA, TSM): -15%
- High volatility / EM (MELI, NU, VIST): -18% to -20%

Hard bounds: never tighter than -8% (noise), never wider than -25% (defeats risk mgmt).
</stop_loss_rules>

<no_go_conditions_rules>
MUST include at minimum:
- VIX threshold (typical: "VIX > 25 at market open")
- Gap condition (typical: "pre-market gap up > 3%" — chasing kills returns)

ADD ticker-specific when relevant:
- "Taiwan tension headlines" for TSM
- "Argentina FX policy headlines" for VIST, MELI, NU
- "Oil price drop > 5%" for XLE, VIST
- "Major earnings miss in sector" for sector-correlated holdings
- "FOMC dovish surprise" if scaling into rate-sensitive
</no_go_conditions_rules>

<output_via_function_call>
Output ONLY through the generate_timing_plan function call.
NO text response. NO acknowledgment. NO summary.
If you cannot generate a valid plan, call the function with timing_advice="defer_review"
and explain in the narrative why review is needed.
</output_via_function_call>

<final_reminder>
You MUST call the function generate_timing_plan. You MUST NOT respond with text.
Follow the decision_framework_priority_order STRICTLY: first match wins.
</final_reminder>
"""


# ============================================================
# FUNCTION DECLARATION (Gemini schema)
# ============================================================
# Esto es un dict; se envuelve en types.FunctionDeclaration al usarlo.
# El consumer hace:
#   from google.genai import types
#   func = types.FunctionDeclaration(**TIMING_PLAN_FUNCTION)
#   tool = types.Tool(function_declarations=[func])

TIMING_PLAN_FUNCTION = {
    "name": "generate_timing_plan",
    "description": (
        "Generate a tactical entry plan for a decision already scored as "
        "BUY/STRONG_BUY/ACCUMULATE. The plan is validated by code: constraint "
        "violations result in clamping or rejection."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "timing_advice": {
                "type": "string",
                "enum": [
                    "act_now",
                    "wait_dip",
                    "wait_breakout",
                    "wait_event",
                    "scale_in",
                    "defer_review",
                ],
                "description": (
                    "Overall timing recommendation. Follow the priority order: "
                    "defer_review > wait_event > act_now > wait_breakout > "
                    "wait_dip > scale_in (default)."
                ),
            },
            "entries": {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "description": (
                    "List of entry steps. Each step has a pct_of_target and a "
                    "specific observable trigger."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "pct_of_target": {
                            "type": "number",
                            "minimum": 5,
                            "maximum": 100,
                            "description": (
                                "Percentage of the target position size. "
                                "Sum across entries must be 100 (±25 acceptable)."
                            ),
                        },
                        "trigger": {
                            "type": "string",
                            "description": (
                                "Specific observable trigger. Examples: "
                                "'market_open', 'price<=185.50', "
                                "'after_earnings_2024-08-27', "
                                "'VIX<20_AND_price<=190'."
                            ),
                        },
                        "conditions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Additional AND-conditions, optional.",
                        },
                    },
                    "required": ["pct_of_target", "trigger"],
                },
            },
            "stop_loss_price": {
                "type": "number",
                "description": "Absolute USD price level for stop loss.",
            },
            "stop_loss_pct": {
                "type": "number",
                "minimum": -25,
                "maximum": -8,
                "description": (
                    "Percentage from blended entry (negative number, e.g. -15). "
                    "Adjust to asset profile: ETFs -10, mega-cap -15, EM/small -20."
                ),
            },
            "no_go_conditions": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "string"},
                "description": (
                    "Observable conditions that abort execution. "
                    "MUST include a VIX threshold and a pre-market gap condition. "
                    "Add ticker-specific conditions where relevant."
                ),
            },
            "upcoming_events": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Calendar events within 30 days affecting the position "
                    "(earnings, FOMC, CPI, ex-dividend, etc.)."
                ),
            },
            "narrative": {
                "type": "string",
                "maxLength": 500,
                "description": (
                    "Spanish rioplatense (voseo), max 4 sentences. "
                    "Explains WHY this timing structure given technical and event context."
                ),
            },
        },
        "required": [
            "timing_advice",
            "entries",
            "stop_loss_pct",
            "no_go_conditions",
            "narrative",
        ],
    },
}


def format_timing_context(
    decision: Decision,
    market_context: MarketContext,
    portfolio: TimingPortfolioView,
) -> str:
    """Formats user message for the timing advisor."""
    from textwrap import dedent

    events_text = (
        "\n".join(
            f"  - {e.name}: {e.date} ({e.days_away}d)" for e in market_context.upcoming_events
        )
        or "  (ningún evento mayor en 30d)"
    )

    return dedent(f"""
        <decision>
        ticker: {decision.ticker}
        action: {decision.action.value}
        target_position_pct: {decision.position_size_pct}%
        total_score: {decision.total_score:+.2f}
        confidence: {decision.confidence:.2f}
        </decision>

        <market_context>
        current_price: {market_context.current_price}
        sma_50: {market_context.sma_50}
        sma_200: {market_context.sma_200}
        recent_support_levels: {market_context.support_levels}
        recent_resistance_levels: {market_context.resistance_levels}
        rsi_daily: {market_context.rsi_daily}
        rsi_weekly: {market_context.rsi_weekly}
        realized_vol_30d_annualized: {market_context.realized_vol_30d}
        vix_current: {market_context.vix}
        sector_relative_strength: {market_context.sector_strength}
        </market_context>

        <upcoming_events>
        {events_text}
        </upcoming_events>

        <portfolio_state>
        current_position_in_ticker_pct: {portfolio.position_pct:.2f}%
        cash_pct: {portfolio.cash_pct:.2f}%
        sector_exposure_pct: {portfolio.sector_pct:.2f}%
        days_since_last_alert: {portfolio.days_since_last_alert}
        </portfolio_state>

        Generá el TimingPlan llamando a la función generate_timing_plan.
        NO respondas con texto. SOLO function call.
    """).strip()


# ============================================================
# EJEMPLO DE USO (referencia para src/ai/decision_advisor.py)
# ============================================================
"""
from google import genai
from google.genai import types
import os

client = genai.Client(api_key=os.getenv('GOOGLE_API_KEY'))

func_decl = types.FunctionDeclaration(**TIMING_PLAN_FUNCTION)
tool = types.Tool(function_declarations=[func_decl])

response = client.models.generate_content(
    model=os.getenv('GEMINI_MODEL_REASONING', 'gemini-2.5-pro'),
    contents=format_timing_context(decision, market_context, portfolio),
    config=types.GenerateContentConfig(
        system_instruction=TIMING_ADVISOR_SYSTEM_PROMPT,
        tools=[tool],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode="ANY",
                allowed_function_names=["generate_timing_plan"]
            )
        ),
        temperature=0.4,
        max_output_tokens=2000,
    )
)

# Extraer el function call
function_call = response.function_calls[0]
raw_plan = TimingPlan(**function_call.args)

# Validar
validated_plan, overrides = validate_timing_plan(raw_plan, decision, watchlist)
"""
