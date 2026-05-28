# Investment Decision Engine

Personal investment decision support system. 3-layer scoring matrix (macro / selection / timing) → actionable buy/sell recommendations. Single user, no auth, no multi-tenant.

**📖 Full specification**: `SPEC.md`. Read the relevant section before starting any major feature. This file is operational memory only.

## Stack

- Python 3.12 · FastAPI · Pydantic v2 · SQLAlchemy 2.0 async · Alembic
- PostgreSQL (Supabase) · httpx async · Polars · DiskCache · tenacity · structlog
- google-genai SDK (Gemini) · APScheduler
- Frontend (separate dir): Next.js 15 + shadcn/ui + Tailwind + lightweight-charts

## Commands

```bash
# Setup
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# DB
alembic upgrade head
alembic revision --autogenerate -m "msg"

# Run
uvicorn src.api.main:app --reload
python -m src.jobs.scheduler

# Quality (must pass before any commit)
ruff check src/ tests/
ruff format src/ tests/
mypy src/
pytest tests/ -v --cov=src

# Frontend
cd frontend && pnpm dev
```

## Conventions

- All I/O is async (httpx, asyncpg). No blocking calls in handlers.
- Pydantic v2 models for ALL data crossing module boundaries. No raw dicts.
- Logger via `structlog`, NEVER `print`.
- Type hints on every public function.
- Tests mirror `src/` structure in `tests/`.
- API responses return Pydantic schemas, never SQLAlchemy models directly.
- Functions ≤50 lines; refactor if longer.

## Anti-patterns (forbidden)

- ❌ Sync HTTP calls in async paths
- ❌ LLM (Gemini) deciding BUY/SELL direction — Gemini only does timing within validated constraints (see SPEC.md §9)
- ❌ Hardcoded API keys, tickers, or thresholds — use config/env always
- ❌ Scoring logic outside `src/scoring/`
- ❌ Loops with DB queries — use bulk operations
- ❌ Tests dependent on real network — mock all external sources

## Scoring constraints (recall before scoring work)

- Layer weights: **Macro 30%, Selection 50%, Timing 20%**
- Score range: **-2.0 to +2.0** per signal, pillar, layer, and total
- Filters eliminate tickers BEFORE scoring (see SPEC.md §6)
- Risk Layer overrides apply AFTER scoring, BEFORE alerts (SPEC.md §11)

## Current state — Watchlist

**Tier 1 (core, 60-70% portfolio)**: MSFT, TSM, SPY, MELI, BRK.B, COST
**Tier 2 (tactical, 20-30%)**: NU, VIST, NVDA, GOOGL, V, LLY, XLE

Special handling:
- **SPY, XLE** → ETFs: skip insider/earnings/analyst pillars, use macro + flows + technical only
- **VIST** → small-cap exception, market cap < $2B allowed
- **NU** → IPO 2021, short history, flag for backtest

## Workflow for any feature

1. Read the relevant SPEC.md section first
2. Describe approach before writing code (Explore → Plan → Implement)
3. Write tests alongside implementation
4. Run quality checks (ruff + mypy + pytest) before considering done
5. Update SPEC.md if architecture decisions change

## Mistakes to avoid (accumulated rules)

<!-- Add a rule here every time Claude makes the same mistake twice. Example:
- When using yfinance, ALWAYS check if data is empty before accessing; yfinance returns empty DataFrames silently on bad tickers
-->

- yfinance no expone analyst counts → eps_revisions filter usa "% cambio en mean EPS estimate" como proxy. Migrar a FMP/TipRanks cuando esté disponible para conteo real de revisions up/down.
- Filtros weekly_downtrend usan SMA en timeframe semanal (SMA50_weekly = 50 semanas, no 50 días). Esto es intencional y refleja el spec.
- Filtros de volumen SIEMPRE en dollar volume (close × shares), nunca shares puras. High-priced stocks fallarían incorrectamente si se mide en shares.
