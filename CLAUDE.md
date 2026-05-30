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

## Estado del scoring por señal (qué falta vs SPEC §6/§7/§9)

- **Timing Advisor (SPEC §9 Mode 2)**: implementado y wireado. `generate_timing_plan` (en `src/ai/decision_advisor.py`) se **inyecta** en `compute_decision(timing_advisor=...)` — el engine sigue determinista/LLM-free; el LLM vive en la capa AI. Gated tras el flag `synthesis` (route) / `with_synthesis` (job) para no gastar Gemini en el dashboard. El plan se persiste (antes de `persist_decision`) y se renderiza en la alerta NEW_STRONG_SIGNAL (bloque "📅 CUÁNDO").
- **smart_money.13d_13g_filings**: implementado vía SEC EDGAR (`src/sources/sec_edgar.py`). CIK resuelto con `company_tickers.json` (no hardcodear CIKs). Requiere `SEC_EDGAR_USER_AGENT` real (con email) antes de pegarle a la API en vivo, o devuelve 403.

### Stubs explícitos pendientes (bloqueados por fuente externa — contribuyen score=0, sin renormalizar)

- **smart_money.13f_top_funds_delta** (peso 0.35): necesita WhaleWisdom o parseo de 13F-HR info tables (XML) + mapa CUSIP→ticker. Decisión consciente: stub hasta tener provider pago o mapa CUSIP curado del watchlist.
- **smart_money.congressional_buys** (peso 0.10): necesita scraping de CapitolTrades (HTML frágil) o disclosures House/Senate. Stub hasta priorizarlo.
- **analyst_filtered** (pilar completo, peso 0.15 en L2): necesita FMP analyst_estimates con analyst-id + 12-18 meses de accuracy tracking forward. Stub hasta arrancar calibración (Sprint 7).
- **sentiment_contrarian.social_sentiment_zscore** (peso 0.0): necesita Reddit/X. Stub post-MVP.
- **Layer 3** `volume_profile`, `options_skew`, `realized_vol_regime`: parcial (solo RSI + S/R scorean hoy).

## Sprint 7 — Backtest framework (entregado, baseline pendiente)

- **Framework live**: `src/backtest/` con pipeline de 3 pasadas (`ingest_run` → `replay_run` → `evaluate_run`), 4 tablas Alembic, 6 PIT wrappers con anti-look-ahead tests, calibration (IC/hit/decile/stability/train-test split), optimizer (grid+ridge), report renderer 8-secciones, CLI `scripts/backtest.py` con 6 subcomandos. 67 tests nuevos, 0 regresiones en producción.
- **Engine cambio único**: `compute_decision(..., weights_override=None)` aditivo. Default `None` es byte-idéntico a producción, pinned por regression test con deep `model_dump` compare. Validador en `WeightsConfig` rechaza pesos negativos, dicts vacíos, keys desconocidas en `layer_weights`.
- **Bloqueado para correr baseline real (Sprint 8)**: 6 PIT-source methods son `NotImplementedError` stubs (FRED ALFRED, SEC Form 4 históricos, FMP earnings calendar histórico, CBOE put/call CSV, yfinance OHLCV con `[start, end]`, Google Trends con `[start, end]`). Listadas en SPEC.md §15 Sprint 8.
- **Limitaciones conocidas que el report renderiza automáticamente (Section 8)**: replay degrada a neutral los pilares L2 (openinsider_cluster, 13d_13g, earnings.surprise, put_call_ratio, google_trends) porque `build_snapshot` persiste dicts raw que `_ReplaySources` no parsea de vuelta a los Pydantic models del engine. Calibración hoy es honest sobre L1+L3 ; L2 selection scores existen pero no informan IC. Extensión scoped a Sprint 8.
- **Comandos**:
  ```
  python scripts/backtest.py ingest --from 2024-01-01 --to 2024-03-31 --universe tier1 --cadence weekly
  python scripts/backtest.py replay --run-id <uuid>
  python scripts/backtest.py evaluate --run-id <uuid>
  python scripts/backtest.py calibrate --run-id <uuid> --optimize     # genera report.md + weights_suggested.yaml
  python scripts/backtest.py report --run-id <uuid> --output docs/backtest/baseline-YYYY-MM-DD.md
  ```
  El subcomando `run` (all-in-one) wirea las 3 pasadas en serie.
- **`weights_version` en `backtest_runs`**: cuando se corre con `--weights-override path/foo.yaml`, persiste `WeightsConfig.stable_hash()` (12-char SHA256), no el path del archivo. Permite auditar qué pesos produjeron una corrida aún si el YAML cambia después.
