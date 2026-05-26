# Investment Decision Engine

Personal investment decision support system. 3-layer scoring matrix (macro / selection / timing) → actionable buy/sell recommendations.

> **Canonical references**: [SPEC.md](SPEC.md) for full spec, [CLAUDE.md](CLAUDE.md) for operational rules.

## Quick start

```bash
# 1. Clone & enter
git clone <repo> investment-engine
cd investment-engine

# 2. Python env (uv)
uv venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell
uv pip install -e ".[dev]"

# 3. Env vars
cp .env.example .env
# → fill in GOOGLE_API_KEY, FRED_API_KEY, TELEGRAM_*, etc.

# 4. Local Postgres
docker compose up -d
alembic upgrade head

# 5. Run API
uvicorn src.api.main:app --reload

# 6. Run scheduler (separate terminal)
python -m src.jobs.scheduler
```

## Project structure

See [SPEC.md §3](SPEC.md#3-estructura-del-proyecto) for the canonical layout.

```
src/
  config.py
  db/            # SQLAlchemy models + Alembic migrations
  sources/       # External data adapters (FRED, yfinance, ...)
  ingestion/     # Parallel fetch orchestrator
  scoring/       # Layer 1/2/3 + risk + decision engine
  ai/            # Gemini synthesis + tactical timing advisor
  jobs/          # APScheduler tasks
  alerts/        # Telegram bot
  api/           # FastAPI routes
frontend/        # Next.js 15 + shadcn/ui (separate workspace)
tests/           # unit / integration / fixtures
scripts/         # backtest, calibration, seed
```

## Quality checks

```bash
ruff check src/ tests/
ruff format src/ tests/
mypy src/
pytest tests/ -v --cov=src
```

All four must pass before any commit.

## Frontend

```bash
cd frontend
pnpm install
pnpm dev
```

## Architecture highlights

- **Deterministic scoring**: layers 1–3 (macro 30%, selection 50%, timing 20%) decide direction and size. Gemini is sandboxed to *tactical timing* under hard validators (see [SPEC.md §9](SPEC.md#9-capa-de-ia--gemini-synthesis--tactical-timing-advisor)).
- **Auditable**: every decision persists a full immutable snapshot of raw signals, intermediate scores, reasoning, and portfolio state.
- **Async-first**: all I/O via `httpx.AsyncClient` + `asyncpg`. Aggressive DiskCache TTLs.

## Watchlist

- **Tier 1 (core, 60-70%)**: MSFT, TSM, SPY, MELI, BRK.B, COST
- **Tier 2 (tactical, 20-30%)**: NU, VIST, NVDA, GOOGL, V, LLY, XLE

Special handling for ETFs (SPY, XLE), small-cap exception (VIST), and short-history (NU) — see [CLAUDE.md](CLAUDE.md).
