# Investment Decision Engine

> Sistema personal de análisis de inversiones basado en matriz de 3 capas (macro / selección / timing) que produce recomendaciones accionables de compra, venta y holding.

---

## 1. Filosofía y Principios

- **Personal-first**: optimizado para un único usuario. Sin auth, sin multi-tenant, sin features de producto SaaS.
- **Determinista**: el mismo input produce el mismo output. La "creatividad" de Claude está aislada en la capa de síntesis, nunca en el scoring.
- **Modular**: cada fuente, cada layer, cada pilar es independiente y testeable.
- **Auditable**: cada decisión guarda inputs completos, scores intermedios y reasoning. Sin black boxes.
- **Incremental**: nunca recomputar todo si no es necesario. Cachear agresivamente.
- **Convergencia > predicción**: una sola señal nunca decide. Solo la **convergencia** de señales en múltiples layers dispara acción.

---

## 2. Stack Técnico

### Backend
- **Python 3.12** (asyncio nativo, type system maduro)
- **FastAPI** + **Pydantic v2** (async, OpenAPI auto, validación nativa)
- **httpx** (HTTP async)
- **Polars** para pipeline de scoring (3-10x más rápido que pandas)
- **pandas** solo donde hay dependencia con libs financieras
- **SQLAlchemy 2.0 async** + **Alembic** (ORM + migrations)
- **APScheduler** (scheduling in-process)
- **DiskCache** (cache local, sin Redis para empezar)
- **tenacity** (retry con backoff exponencial)
- **structlog** (logging estructurado)
- **google-genai** SDK (capa de IA — Gemini)

### Datos
- **PostgreSQL** vía **Supabase** (free tier)
- Cache: DiskCache local → upgrade a Redis si hace falta

### Frontend
- **Next.js 15** App Router + **TypeScript**
- **shadcn/ui** + **Tailwind**
- **lightweight-charts** (TradingView, open source) para gráficos financieros
- **Recharts** para dashboards
- **TanStack Query** para fetch

### Deploy
- Backend: **Railway**
- Frontend: **Vercel**
- DB: **Supabase**
- Target costo: <$20/mes

---

## 3. Estructura del Proyecto

```
investment-engine/
├── CLAUDE.md                       # Este archivo
├── README.md
├── pyproject.toml                  # uv como package manager
├── .env.example
├── docker-compose.yml              # Postgres local para dev
├── alembic.ini
│
├── src/
│   ├── config.py                   # pydantic-settings
│   │
│   ├── db/
│   │   ├── models.py               # SQLAlchemy
│   │   ├── session.py
│   │   └── migrations/
│   │
│   ├── sources/                    # Cada fuente externa, normalizada
│   │   ├── base.py                 # AbstractSource con retry/cache
│   │   ├── fred.py                 # Macro (FRED API)
│   │   ├── yfinance_src.py         # Market data, options, earnings
│   │   ├── openinsider.py          # Insider trading (scraping)
│   │   ├── fmp.py                  # FinancialModelingPrep
│   │   ├── google_trends.py        # pytrends
│   │   ├── newsapi.py
│   │   ├── glassnode.py            # On-chain crypto
│   │   └── coingecko.py
│   │
│   ├── ingestion/
│   │   ├── orchestrator.py         # Fetch paralelo
│   │   └── normalizers.py
│   │
│   ├── scoring/
│   │   ├── base.py                 # Signal, PillarScore, LayerScore
│   │   ├── layer1_macro.py
│   │   ├── layer2_selection.py
│   │   ├── layer3_timing.py
│   │   ├── filters.py              # Filtros eliminatorios
│   │   ├── risk.py                 # Risk management overlay
│   │   ├── aggregator.py
│   │   └── decision_engine.py      # Orquestador final
│   │
│   ├── ai/
│   │   ├── client.py               # google-genai wrapper con retry
│   │   ├── decision_advisor.py     # Tactical timing (when to buy)
│   │   ├── validators.py           # Hard constraints en outputs del LLM
│   │   ├── prompts/
│   │   │   ├── synthesis.py        # Reasoning de la decisión
│   │   │   ├── timing_advisor.py   # Plan táctico accionable
│   │   │   ├── news_extract.py     # Estructura noticias
│   │   │   └── anomaly.py          # Detecta regímenes raros
│   │   └── schemas.py              # Pydantic + FunctionDeclaration schemas
│   │
│   ├── jobs/
│   │   ├── scheduler.py
│   │   ├── daily.py
│   │   ├── weekly.py
│   │   └── monthly.py
│   │
│   ├── alerts/
│   │   └── telegram.py
│   │
│   └── api/
│       ├── main.py
│       ├── routes/
│       │   ├── decisions.py
│       │   ├── tickers.py
│       │   ├── macro.py
│       │   └── history.py
│       └── deps.py
│
├── frontend/
│   ├── app/
│   │   ├── page.tsx                # Dashboard principal
│   │   ├── ticker/[symbol]/
│   │   ├── macro/
│   │   └── history/
│   ├── components/
│   └── lib/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│
└── scripts/
    ├── backtest.py
    ├── calibrate_weights.py
    └── seed_universe.py
```

---

## 4. Modelos de Datos Core

```python
# src/scoring/base.py

from pydantic import BaseModel, Field
from datetime import datetime
from typing import Literal
from enum import Enum

class ActionType(str, Enum):
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    ACCUMULATE = "ACCUMULATE"
    HOLD = "HOLD"
    TRIM = "TRIM"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"

class Signal(BaseModel):
    name: str
    value: float                     # Valor crudo
    score: float = Field(ge=-2, le=2)
    weight: float                    # Peso dentro del pilar
    source: str
    timestamp: datetime
    metadata: dict = {}

class PillarScore(BaseModel):
    pillar: str
    score: float = Field(ge=-2, le=2)
    weight: float
    signals: list[Signal]

class LayerScore(BaseModel):
    layer: Literal["macro", "selection", "timing"]
    score: float = Field(ge=-2, le=2)
    weight: float                    # Peso en el score final
    pillars: list[PillarScore]
    regime: str | None = None        # Solo Layer 1
    computed_at: datetime

class EntryStep(BaseModel):
    pct_of_target: float             # % de la position target a comprar
    trigger: str                     # "market_open", "price<=180", "post_earnings"
    conditions: list[str] = []       # Conditions adicionales

class TimingPlan(BaseModel):
    """Plan táctico generado por Claude Advisor (solo si action es positiva)."""
    timing_advice: Literal[
        "act_now", "wait_dip", "wait_breakout",
        "wait_event", "scale_in", "defer_review"
    ]
    entries: list[EntryStep]         # Plan de entradas (sumadas deben = 100%)
    stop_loss_price: float | None
    stop_loss_pct: float | None      # vs entry blended
    no_go_conditions: list[str]      # ["VIX>25", "Gap up >3%"]
    upcoming_events: list[str]       # Earnings, FOMC, CPI, dividends
    narrative: str                   # Reasoning del timing en lenguaje natural
    generated_at: datetime

class Decision(BaseModel):
    ticker: str
    timestamp: datetime
    total_score: float = Field(ge=-2, le=2)
    action: ActionType               # Decidida por scoring determinista
    position_size_pct: float
    layers: list[LayerScore]
    reasoning_md: str                # Reasoning general (Claude synthesis)
    timing_plan: TimingPlan | None   # Plan táctico (solo si action ∈ BUY family)
    confidence: float = Field(ge=0, le=1)
    risk_overrides: list[str] = []   # Si Risk Layer modificó algo
    claude_overrides: list[str] = [] # Si Validator rechazó algo de Claude
```

### Schema de DB (resumen de tablas clave)

```sql
-- Raw data
macro_indicators (date, indicator, value, source, fetched_at)
prices (ticker, date, open, high, low, close, volume, source)
insider_transactions (ticker, date, insider_name, role, transaction_type, shares, price, value)
analyst_ratings (ticker, date, firm, analyst, action, price_target, prev_target, accuracy_score)
earnings_estimates (ticker, period, estimate_eps, actual_eps, revisions_up_30d, revisions_down_30d)
news_articles (id, ticker, date, source, title, url, sentiment_score, claude_summary)
options_metrics (ticker, date, put_call_ratio, iv_rank, skew_25d, gex)
onchain_metrics (ticker, date, metric, value)

-- Computed scores (snapshot por fecha)
layer_scores (id, ticker, layer, date, score, pillars_json)
decisions (id, ticker, date, total_score, action, position_size, reasoning_md, layers_json)

-- Tracking
predictions_outcomes (decision_id, evaluated_at, days_elapsed, return_pct, vs_benchmark_pct, hit)
analyst_accuracy (firm, analyst, last_updated, hit_rate_3m, hit_rate_6m, hit_rate_12m, n_predictions)
```

---

## 5. Layer 1 — Macro (peso 30%)

```python
LAYER1_SIGNALS = {
    "yield_curve_2s10s": {
        "weight": 0.20,
        "source": "FRED:T10Y2Y",
        "thresholds": {  # bp
            2: lambda x: x > 100,
            1: lambda x: 50 < x <= 100,
            0: lambda x: 0 < x <= 50,
           -1: lambda x: -50 < x <= 0,
           -2: lambda x: x <= -50,
        }
    },
    "hy_spreads": {
        "weight": 0.20,
        "source": "FRED:BAMLH0A0HYM2",
        "thresholds": {
            2: lambda x: x < 350,
            1: lambda x: 350 <= x < 450,
            0: lambda x: 450 <= x < 550,
           -1: lambda x: 550 <= x < 650,
           -2: lambda x: x >= 650,
        }
    },
    "nfci": {  # National Financial Conditions Index
        "weight": 0.20,
        "source": "FRED:NFCI",
        "thresholds": {
            2: lambda x: x < -0.5,
            1: lambda x: -0.5 <= x < 0,
            0: lambda x: 0 <= x < 0.25,
           -1: lambda x: 0.25 <= x < 0.5,
           -2: lambda x: x >= 0.5,
        }
    },
    "ism_pmi": {
        "weight": 0.15,
        "source": "ISM (mensual, manual o FMP)",
        "thresholds": {
            2: lambda x: x > 55,
            1: lambda x: 50 < x <= 55,
            0: lambda x: 48 <= x <= 50,
           -1: lambda x: 45 <= x < 48,
           -2: lambda x: x < 45,
        }
    },
    "vix": {
        "weight": 0.15,
        "source": "yfinance:^VIX",
        "thresholds": {
            2: lambda x: x < 15,
            1: lambda x: 15 <= x < 20,
            0: lambda x: 20 <= x < 25,
           -1: lambda x: 25 <= x < 30,
           -2: lambda x: x >= 30,
        }
    },
    "dxy_trend": {  # vs SMA200
        "weight": 0.10,
        "source": "yfinance:DX-Y.NYB",
        "thresholds": {
            2: lambda pct: pct < -5,
            1: lambda pct: -5 <= pct < -1,
            0: lambda pct: -1 <= pct < 1,
           -1: lambda pct: 1 <= pct < 5,
           -2: lambda pct: pct >= 5,
        }
    },
}

REGIMES = {
    "risk_on_strong":  (1.0,  10.0, "80-100%"),
    "risk_on":         (0.3,   1.0, "60-80%"),
    "neutral":        (-0.3,   0.3, "40-60%"),
    "defensive":      (-1.0,  -0.3, "20-40%"),
    "risk_off":      (-10.0,  -1.0, "0-20%"),
}
```

---

## 6. Layer 2 — Selección (peso 50%)

### Filtros eliminatorios (corren ANTES de scorear, retornan score=-3)

```python
ELIMINATING_FILTERS = [
    "volume_30d_avg < 5_000_000",          # Liquidez insuficiente
    "insider_net_value_30d < -5_000_000",   # Ventas insider masivas
    "eps_revisions_up_pct_90d < 30",       # Momentum negativo
    "price < SMA200_weekly AND price < SMA50_weekly",  # Downtrend clear
    "market_cap < 500_000_000",            # Smallcap excluido (a menos que opt-in)
]
```

### Pilares con pesos

```python
LAYER2_PILLARS = {
    "smart_money": {
        "weight": 0.30,
        "signals": {
            "insider_cluster_buying": 0.40,    # 3+ insiders comprando últimos 90d
            "13f_top_funds_delta": 0.35,       # Cambio en posición de top funds
            "13d_13g_filings": 0.15,           # Activist filings
            "congressional_buys": 0.10,         # Capitol Trades
        }
    },
    "earnings_momentum": {
        "weight": 0.30,
        "signals": {
            "eps_revisions_pct_90d": 0.50,     # % analistas subiendo estimates
            "earnings_surprise_last_q": 0.30,  # Beat & raise
            "sales_growth_yoy": 0.20,
        }
    },
    "analyst_filtered": {
        "weight": 0.15,
        "signals": {
            "tier1_upgrades_count": 0.50,      # Solo analistas con hit_rate >55%
            "consensus_target_upside": 0.30,
            "rating_changes_velocity": 0.20,
        }
    },
    "sentiment_contrarian": {
        "weight": 0.15,
        "signals": {
            "google_trends_extreme": 0.30,     # Búsquedas extremas = techo
            "short_interest_dynamics": 0.35,   # SI alto + insider buy = squeeze setup
            "social_sentiment_zscore": 0.20,
            "put_call_ratio": 0.15,
        }
    },
    "valuation": {
        "weight": 0.10,
        "signals": {
            "pe_vs_sector_historical": 0.40,
            "fcf_yield_vs_10y": 0.35,
            "peg_ratio": 0.25,
        }
    },
}
```

---

## 7. Layer 3 — Timing (peso 20%)

```python
LAYER3_SIGNALS = {
    "support_resistance_distance": 0.25,
    "volume_profile": 0.20,
    "options_skew": 0.20,
    "rsi_weekly": 0.20,
    "realized_vol_regime": 0.15,
}
```

Implementación con **pandas-ta** o **TA-Lib** para indicadores estándar. Options skew vía yfinance options chain.

---

## 8. Decision Mapping

```python
def map_score_to_action(total_score: float) -> tuple[ActionType, float]:
    """Returns (action, position_size_pct).
    Position size es % del portfolio total."""
    if total_score > 1.5:
        return ActionType.STRONG_BUY, 10.0
    elif total_score > 0.8:
        return ActionType.BUY, 7.5
    elif total_score > 0.3:
        return ActionType.ACCUMULATE, 5.0
    elif total_score > -0.3:
        return ActionType.HOLD, 0.0
    elif total_score > -0.8:
        return ActionType.TRIM, -50.0     # Reducir 50% posición actual
    elif total_score > -1.5:
        return ActionType.SELL, -75.0
    else:
        return ActionType.STRONG_SELL, -100.0


def aggregate_layers(macro: LayerScore, selection: LayerScore, timing: LayerScore) -> float:
    return (
        macro.score * 0.30 +
        selection.score * 0.50 +
        timing.score * 0.20
    )
```

---

## 9. Capa de IA — Gemini (Synthesis + Tactical Timing Advisor)

El scoring determinista (Layers 1-3) decide la **dirección y magnitud** (BUY/SELL/HOLD + position size target). El LLM (Gemini) opera en dos modos complementarios:

### Modo 1: Synthesis
Toma scores + raw signals → genera reasoning markdown legible. No modifica scores ni acción.

### Modo 2: Tactical Timing Advisor
Toma la decisión del scoring + contexto reciente (precio, eventos, macro) → genera `TimingPlan` accionable.

**Lo que el Advisor PUEDE hacer:**
- Confirmar entrada inmediata
- Diferir entrada con trigger específico ("esperar pullback a $X")
- Escalonar entries en múltiples tramos con conditions
- Definir stop loss específico en nivel técnico
- Listar no-go conditions (VIX, gaps, eventos)
- Flaggear eventos próximos relevantes (earnings, FOMC, CPI, dividends)

**Constraints duros (validados en `src/ai/validators.py`, no en prompt):**
- ❌ NO upgrade de acción (HOLD/SELL → BUY) → código rechaza
- ❌ NO recomendar ticker fuera del watchlist activo → código rechaza
- ❌ NO contradecir señal negativa del scoring → código rechaza
- ❌ NO cambiar position size más de ±25% del target → código clampea
- ❌ Stop loss más extremo que -25% o más laxo que -8% → código clampea

### Validador post-LLM

```python
# src/ai/validators.py

def validate_timing_plan(
    plan: TimingPlan,
    decision: Decision,
    watchlist: set[str]
) -> tuple[TimingPlan, list[str]]:
    """
    Returns (validated_plan, list_of_overrides_applied).
    Si el plan viola constraints, se ajusta o se reemplaza por default.
    """
    overrides = []
    
    # 1. Si action es HOLD o negativa, no debe haber timing plan activo
    if decision.action in (ActionType.HOLD, ActionType.TRIM,
                            ActionType.SELL, ActionType.STRONG_SELL):
        if plan.timing_advice not in ("defer_review",):
            overrides.append(f"Forzado a defer_review (action={decision.action})")
            plan.timing_advice = "defer_review"
            plan.entries = []
    
    # 2. Sum de entries entre 75% y 125% del target
    total_pct = sum(e.pct_of_target for e in plan.entries)
    if not 75 <= total_pct <= 125:
        overrides.append(f"Entries sum {total_pct}% fuera de rango, normalizado a 100%")
        factor = 100 / total_pct if total_pct > 0 else 0
        for e in plan.entries:
            e.pct_of_target *= factor
    
    # 3. Stop loss entre -8% y -25%
    if plan.stop_loss_pct is not None:
        if plan.stop_loss_pct < -25:
            overrides.append(f"Stop loss {plan.stop_loss_pct}% < -25%, clampeado")
            plan.stop_loss_pct = -25
        elif plan.stop_loss_pct > -8:
            overrides.append(f"Stop loss {plan.stop_loss_pct}% > -8%, clampeado")
            plan.stop_loss_pct = -8
    
    return plan, overrides
```

### Patrón de uso (google-genai SDK)

```python
from google import genai
from google.genai import types
import os

client = genai.Client(api_key=os.getenv('GOOGLE_API_KEY'))

# 1. Synthesis (reasoning general)
def synthesize_decision(decision: Decision, raw_signals: dict) -> str:
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL_REASONING,  # gemini-2.5-pro
        contents=format_decision_context(decision, raw_signals),
        config=types.GenerateContentConfig(
            system_instruction=SYNTHESIS_SYSTEM_PROMPT,
            max_output_tokens=1500,
            temperature=0.3,  # baja para consistencia
        )
    )
    return response.text


# 2. Tactical Timing Advisor (solo si action es positiva)
def generate_timing_plan(
    decision: Decision,
    market_context: MarketContext,
    portfolio: Portfolio
) -> TimingPlan | None:
    if decision.action in (ActionType.HOLD, ActionType.TRIM,
                            ActionType.SELL, ActionType.STRONG_SELL):
        return None
    
    tool = types.Tool(function_declarations=[TIMING_PLAN_FUNCTION])
    
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL_REASONING,
        contents=format_timing_context(decision, market_context, portfolio),
        config=types.GenerateContentConfig(
            system_instruction=TIMING_ADVISOR_SYSTEM_PROMPT,
            tools=[tool],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY",  # Forzar function call
                    allowed_function_names=["generate_timing_plan"]
                )
            ),
            temperature=0.4,
        )
    )
    
    # Extraer function call
    function_call = response.function_calls[0]
    raw_plan = TimingPlan(**function_call.args)
    
    validated_plan, overrides = validate_timing_plan(
        raw_plan, decision, get_active_watchlist()
    )
    
    if overrides:
        logger.warning("llm_timing_overrides", 
                      ticker=decision.ticker, overrides=overrides)
    
    return validated_plan


# 3. Extracción estructurada de noticias
EXTRACT_ANALYST_CALL_FUNCTION = types.FunctionDeclaration(
    name="extract_analyst_call",
    description="Extract structured analyst call from news text",
    parameters={
        "type": "object",
        "properties": {
            "firm": {"type": "string"},
            "analyst": {"type": "string"},
            "ticker": {"type": "string"},
            "action": {"enum": ["upgrade", "downgrade", "initiate", "reiterate"]},
            "price_target": {"type": "number"},
            "previous_target": {"type": "number"},
            "rating": {"type": "string"},
            "date": {"type": "string", "format": "date"}
        },
        "required": ["firm", "ticker", "action"]
    }
)
```

### Modelos a usar
- **gemini-2.5-pro** → Synthesis + Timing Advisor (GA, estable, default)
- **gemini-3.1-pro-preview** → Upgrade path cuando esté GA (mejor en agentic finance según Google)
- **gemini-2.5-flash** → Extracción masiva (noticias, transcripts, sentiment de tweets)
- **gemini-3-flash** → Alternativa Flash más reciente, monitorear ratio price/quality

Variables de entorno para selección dinámica:
- `GEMINI_MODEL_REASONING=gemini-2.5-pro` (cambiable a 3.1 preview con un env var)
- `GEMINI_MODEL_EXTRACTION=gemini-2.5-flash`

### Notas específicas de Gemini (vs Claude)

1. **System prompt va separado** (`system_instruction` en config), no en messages.
2. **Tool config con `mode="ANY"`** fuerza function call (equivalente a `tool_choice` en Claude).
3. **Output structurado** via `response.function_calls[0].args`, no `response.content[0].input`.
4. **Gemini tiende a hallucinear citas** — todos los prompts tienen grounding constraint explícito ("Use ONLY numbers explicitly present in the input").
5. **Gemini puede driftear de formato estricto** — los prompts incluyen "FORMAT LOCK" con ejemplo literal.
6. **Context window 1M tokens** — podemos meter más contexto histórico sin preocuparnos.
7. **Temperature**: 0.3 para synthesis (consistencia), 0.4 para timing (creatividad táctica acotada).

---

## 10. Performance & Optimización

### Reglas no negociables

1. **Async en todo I/O.** Toda llamada externa con `httpx.AsyncClient`.
2. **Parallel fetching** con `asyncio.gather` para todas las fuentes de un ticker.
3. **Caching agresivo (DiskCache)** con TTL por tipo:
   - Precios intradía: **60s**
   - Precios EOD: **24h**
   - Earnings/estimates: **6h**
   - 13F filings: **24h**
   - Macro FRED: **4h**
   - News articles: **12h**
   - Layer scores (mismo ticker, mismo día): **hasta próximo update programado**
4. **Lazy Layer 2**: solo computar para tickers que pasan Layer 1 + filtros eliminatorios.
5. **Batch DB ops**: nunca un INSERT por iteración. Usar `bulk_insert_mappings`.
6. **Vectorizar con Polars** cuando el universo es >50 tickers.
7. **Incremental scoring**: si solo cambió 1 señal, recomputar solo el pilar afectado.

### Patrón canónico de fetch paralelo

```python
async def fetch_ticker_full(ticker: str) -> TickerData:
    async with httpx.AsyncClient(timeout=30) as client:
        results = await asyncio.gather(
            sources.yfinance.fetch_price(client, ticker),
            sources.openinsider.fetch_insider(client, ticker),
            sources.fmp.fetch_estimates(client, ticker),
            sources.yfinance.fetch_options(client, ticker),
            sources.google_trends.fetch(client, ticker),
            return_exceptions=True
        )
    return TickerData.from_results(ticker, results)
```

### Retry pattern (todas las fuentes externas)

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
async def fetch_with_retry(client, url, **kwargs):
    response = await client.get(url, **kwargs)
    response.raise_for_status()
    return response.json()
```

---

## 11. Risk Management Layer (HARD CODED, post-decision)

```python
class RiskLimits(BaseModel):
    MAX_POSITION_PCT: float = 10.0
    MAX_SECTOR_PCT: float = 30.0
    MAX_CORRELATED_PCT: float = 40.0   # Grupo de high correlation
    MIN_CASH_PCT: float = 10.0
    STOP_LOSS_PCT: float = -15.0       # Trail desde entrada
    
    def validate_and_override(
        self,
        decision: Decision,
        portfolio: Portfolio
    ) -> Decision:
        """Override decision si viola límites. Log override."""
        # Si BUY pero ya tenés 10% en el ticker → reduce a HOLD
        # Si BUY pero sector ya en 30% → reduce a HOLD
        # Si SELL traería cash >90% → mantener mínimo de exposición
        ...
```

Risk Layer corre **después** del scoring, **antes** de enviar alerta. Cualquier override se loggea en `decision.risk_overrides`.

---

## 12. Scheduling

```python
# src/jobs/scheduler.py
from apscheduler.schedulers.asyncio import AsyncIOScheduler

scheduler = AsyncIOScheduler(timezone='America/New_York')

# DAILY 7:00 ET (pre-market): update macro + check alertas
scheduler.add_job(daily_update, 'cron', hour=7, minute=0)

# WEEKLY lunes 8:00 ET: Layer 1 + Layer 3 full refresh
scheduler.add_job(weekly_refresh, 'cron', day_of_week='mon', hour=8)

# MONTHLY primer día hábil 9:00 ET: Layer 2 full recompute
scheduler.add_job(monthly_full_recompute, 'cron', day=1, hour=9)

# INTRADAY cada 15 min durante market hours: precios + stop loss check
scheduler.add_job(
    intraday_check, 'interval', minutes=15,
    start_date='09:30', end_date='16:00'
)
```

---

## 13. Alertas (Telegram)

Trigger conditions:
- Score de un ticker cambia **>0.5** en <7 días → alerta normal **con timing plan**
- Nuevo **STRONG_BUY** o **STRONG_SELL** → alerta inmediata con timing plan completo
- Stop loss alcanzado → alerta crítica con botones inline (sell now / hold)
- Régimen macro cruza umbral (Layer 1 cambia categoría) → alerta diaria
- Anomalía detectada por Claude → alerta de review
- Trigger de entrada del timing plan activado (ej. precio toca soporte target) → alerta de ejecución

Bot config: usar `python-telegram-bot` con webhook (no polling) si se deploya en Railway.

### Formato del mensaje de alerta

```
🟢 BUY NVDA · score 1.24 · target 7.5% portfolio

📅 CUÁNDO:
  ✓ 50% mañana al open
  ✓ 25% si pullback a $XXX (soporte SMA50)
  ✓ 25% reservado post-earnings (Aug 27)

🛑 NO COMPRAR SI:
  • VIX > 25 mañana
  • Gap up >3% pre-market

🎯 STOP LOSS: $XXX (-15% blended)

📌 EVENTOS:
  • Earnings 27/8 → volatilidad esperada
  • FOMC 18/9 → posible re-pricing

📝 RAZÓN (resumen):
  Convergencia fuerte: insider cluster buying (3 ejecutivos
  últimos 60d) + revisiones EPS +18% + macro risk-on. 
  Layer 3 muestra setup técnico limpio en zona de soporte.

[Ver detalle completo] [Marcar ejecutado] [Snooze 1d]
```

---

## 14. Tracking & Backtest

Cada decisión guarda **snapshot inmutable** de:
- Todas las señales raw (no solo scores)
- Scores intermedios por pilar
- Score final + acción
- Reasoning generado
- Estado del portfolio en ese momento

A 30/60/90 días post-decisión, job evalúa outcome:
- Return vs entry
- Return vs S&P 500 (alpha)
- Hit/miss según dirección

Esto alimenta:
- **Calibración de pesos** (qué pilares predicen mejor)
- **Accuracy tracking de analistas** (cuáles tienen edge real, para Layer 2)
- **Backtest de cambios al modelo** antes de aplicar en vivo

---

## 15. Secuencia de Implementación

### Sprint 1 — Infraestructura (días 1-3)
- [ ] Setup proyecto con `uv`, pyproject, .env
- [ ] Supabase project + schema + Alembic migrations
- [ ] `AbstractSource` con retry + cache + tests
- [ ] Implementar FRED + yfinance + OpenInsider
- [ ] Logging con structlog

### Sprint 2 — Layer 1 (días 4-5)
- [ ] LayerScore models
- [ ] Layer 1 macro completo con tests
- [ ] Job diario que persiste scores
- [ ] Endpoint `GET /macro/current` y `GET /macro/history`

### Sprint 3 — Layer 2 (días 6-10)
- [ ] Filtros eliminatorios
- [ ] Pilar smart_money (OpenInsider + WhaleWisdom scraping)
- [ ] Pilar earnings_momentum (FMP)
- [ ] Pilar analyst_filtered (con tracking de accuracy)
- [ ] Pilar sentiment_contrarian (Google Trends + put/call)
- [ ] Pilar valuation
- [ ] Tests con tickers de validación (AAPL, NVDA, etc.)

### Sprint 4 — Layer 3 + Decision (días 11-13)
- [ ] Layer 3 timing con pandas-ta
- [ ] Aggregator + map_score_to_action
- [ ] Risk Management overlay
- [ ] Decision Engine completo

### Sprint 5 — Claude + Alertas (días 14-16)
- [ ] Claude client con retry
- [ ] Synthesis prompt + structured outputs
- [ ] News extraction batch job
- [ ] Telegram bot + webhook

### Sprint 6 — Frontend (días 17-21)
- [ ] Setup Next.js + shadcn
- [ ] Dashboard principal (macro + watchlist + decisions)
- [ ] Página por ticker con drill-down a pilares
- [ ] History con outcomes

### Sprint 7 — Backtest & Calibración: framework (días 22-25) ✅
- [x] Backtest engine sobre data histórica — 3-pass pipeline (`ingest` → `replay` → `evaluate`) en `src/backtest/`, 4 tablas Alembic con aislamiento por `run_id`
- [x] Análisis de qué señales tienen edge — `analyze_run` produce IC (Spearman), hit rate, decile lift, train/test split, stability flag por signal / pillar / layer / total
- [x] Calibración inicial de pesos — optimizer (grid restringido + ridge no-negativo) emite `weights_suggested.yaml`; engine acepta `weights_override: WeightsConfig` aditivo sin tocar el path de producción (`weights_override=None` byte-idéntico a producción, pinned por test)
- [x] CLI `scripts/backtest.py` con 6 subcomandos (ingest / replay / evaluate / run / calibrate / report)
- [x] Spec: `docs/superpowers/specs/2026-05-29-sprint7-backtest-calibration-design.md`
- [x] Plan: `docs/superpowers/plans/2026-05-29-sprint7-backtest-calibration.md`

**Pendiente (movido a Sprint 8): baseline real.** Las 6 PIT-source methods quedaron como `NotImplementedError` (FRED ALFRED, SEC EDGAR Form 4 históricos, FMP earnings calendar histórico, CBOE put/call CSV, yfinance OHLCV con `[start, end]`, Google Trends con `[start, end]`). `docs/backtest/baseline-YYYY-MM-DD.md` aún no se generó — bloqueado por estas integraciones + run de varias horas con rate limits.

### Sprint 8 — Baseline real & Sprint-7 follow-ups (días 26-29)
- [x] Implementar las 6 PIT source endpoints listadas arriba (con rate-limiting + cache agresivo)
  - FRED ALFRED: `fetch_observations_alfred(series_id, realtime_end)` con `realtime_start=1776-07-04` (toda la timeline de vintages, server-side filter)
  - yfinance OHLCV: `fetch_ohlcv(ticker, start, end)` → `polars.DataFrame` (end inclusivo, schema tipado para empty)
  - SEC EDGAR Form 4: `fetch_form4_filings(ticker, start, end)` con CIK lookup + `acceptanceDateTime` como ancla PIT (fallback a `filingDate` si falta)
  - SEC EDGAR 13D/13G: `fetch_13d_13g_filings(ticker, start, end)` (mismo backbone, filtra `TRACKED_FORMS`)
  - FMP earnings: `fetch_earning_calendar(ticker, start, end)` contra `/v3/historical/earning_calendar/{symbol}` (paid tier; guard `ValueError` cuando falta key)
  - CBOE put/call: `fetch_putcall_daily(start, end)` parsea CSV de `EQUITY_pc.csv` con variantes de header (`DATE`/`Date`, `RATIO`/`P/C Ratio`)
- [ ] Extender `build_snapshot` con fundamentals L2 (company_info, short_interest, valuation, quarterly_revenue, eps_trend, sector) + parser bridges en `_ReplaySources` para que pillars L2 dejen de degradar a neutral
- [ ] Resolver follow-ups del final review:
  - I4: `replay --weights-override` silencioso en segundo run (forzar `--force` o run-child)
  - [x] M1: GoogleTrends anti-look-ahead test ahora verifica `start` y `end` exactos (no solo `end=` kwarg)
  - [x] M2: `GoogleTrendsSource.fetch_interest_over_time` ahora acepta `keyword` / `start` / `end` (mapea a `timeframe="YYYY-MM-DD YYYY-MM-DD"`); el wrapper `GoogleTrendsPIT.fetch_interest_pit` retorna `TrendSeries` (era `dict[str, Any]`)
  - M3: agregar `UniqueConstraint` en `backtest_outcomes(decision_id, window_days)` y `backtest_decisions(snapshot_id, run_id)`
  - M4: guard `entry_price <= 0` en `compute_outcome`
  - M5: Top/Bottom signals en report.md se solapan cuando hay <6 signals
  - M6: `layer3_signal_weights` no exige completitud (keys faltantes pueden hacer sum > 1.0)
  - M7: `BacktestDecisionRow.price_at_entry` vs `decisions.entry_price` se computan diferente — documentar en analytics
- [ ] Correr `python scripts/backtest.py run --from 2023-01-01 --to 2024-12-31 --universe tier1,tier2` end-to-end
- [ ] Hand-review y commit de `docs/backtest/baseline-2026-MM-DD.md` + `reports/backtest/<run_id>/weights_suggested.yaml`

---

## 16. Variables de Entorno (.env.example)

```bash
# === AI (Gemini) ===
GOOGLE_API_KEY=
GEMINI_MODEL_REASONING=gemini-2.5-pro      # Synthesis + Timing Advisor
GEMINI_MODEL_EXTRACTION=gemini-2.5-flash   # News, sentiment, batch extraction

# === Data Sources ===
FRED_API_KEY=
FMP_API_KEY=
NEWSAPI_KEY=
ALPHA_VANTAGE_KEY=
GLASSNODE_API_KEY=         # Opcional, si trabajás cripto

# === Database ===
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db
DATABASE_URL_SYNC=postgresql://user:pass@host:5432/db  # Para Alembic

# === Cache ===
CACHE_DIR=./cache
REDIS_URL=                 # Opcional, futuro

# === Alerts ===
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# === App ===
APP_ENV=dev                # dev | prod
LOG_LEVEL=INFO
TIMEZONE=America/Santiago

# === Universe ===
# Tier 1: Core holdings (60-70% del portfolio, 8-15% por posición)
TIER_1_TICKERS=MSFT,TSM,SPY,MELI,BRK.B,COST

# Tier 2: Tactical/Satellite (20-30% del portfolio, 3-8% por posición)
TIER_2_TICKERS=NU,VIST,NVDA,GOOGL,V,LLY,XLE

# Special handling
ETF_TICKERS=SPY,XLE                      # Skip insider/earnings/analyst logic
SMALL_CAP_EXCEPTIONS=VIST                # Permitido sub-$2B market cap
SHORT_HISTORY_FLAG=NU                    # IPO 2021, history limitada para backtest
```

---

## 17. Comandos de Desarrollo

```bash
# Setup inicial
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# DB
alembic upgrade head
python scripts/seed_universe.py

# Run API
uvicorn src.api.main:app --reload

# Run scheduler standalone
python -m src.jobs.scheduler

# Tests
pytest tests/ -v --cov=src

# Frontend
cd frontend && pnpm install && pnpm dev

# Backtest
python scripts/backtest.py --from 2023-01-01 --to 2024-12-31 --universe sp100

# Calibrar pesos a partir de outcomes históricos
python scripts/calibrate_weights.py
```

---

## 18. Anti-Patterns Prohibidos

- ❌ Llamadas síncronas en hot path
- ❌ Recomputar todo cuando solo cambió 1 señal
- ❌ Hardcodear API keys, tickers o thresholds (todo en config)
- ❌ Lógica de scoring fuera de `src/scoring/`
- ❌ **Claude decidiendo dirección (BUY/SELL/HOLD)** — esa es del scoring determinista. Claude solo decide timing táctico DENTRO de constraints validados en `src/ai/validators.py`. Cualquier intento de Claude de upgrade/override se loggea y se rechaza.
- ❌ Loops con queries DB (usar batch ops)
- ❌ `print` debugging (usar structlog)
- ❌ Mutar estado global desde handlers async
- ❌ Tests que dependen de network real (mockear sources)
- ❌ Más de 1 archivo por feature al inicio (preferir un módulo grande sobre 10 pequeños prematuros)

---

## 19. Definición de "Done" por Feature

1. Tests unitarios pasan (cobertura >80% en `src/scoring/`)
2. Expuesta en endpoint API con OpenAPI doc auto-generada
3. Reflejada en UI si corresponde
4. Documentada en README sección correspondiente
5. Logging estructurado en cada step crítico
6. Verificada con al menos un caso real conocido (smoke test)

---

## 20. Notas para Claude Code

- Usa `uv` como package manager (más rápido que pip/poetry)
- Cuando agregues una fuente nueva, hereda de `AbstractSource` y agrega tests con responses mockeados (fixtures en `tests/fixtures/`)
- Cada PR/commit debe pasar: `ruff check`, `mypy src/`, `pytest`
- Para data exploratoria, podés usar notebooks en `notebooks/` pero **nunca** código de producción ahí
- Si una API rate limita, NO la spammees con retries: respeta el `Retry-After` header
- Las decisiones se guardan **siempre**, incluso HOLD, para tener trazabilidad completa
- Antes de cambiar pesos del modelo, correr backtest sobre data histórica y comparar
