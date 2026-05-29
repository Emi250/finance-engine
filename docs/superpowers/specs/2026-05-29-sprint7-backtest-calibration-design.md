# Sprint 7 — Backtest & Calibración: Design Spec

**Status:** approved (design phase)
**Date:** 2026-05-29
**Owner:** Emilio
**Related SPEC sections:** §6 (filters), §7 (scoring), §11 (risk), §14 (tracking & backtest), §15 (sprints)

---

## 1. Goal

Build a historical replay engine for the 3-layer scoring matrix that:

1. Reconstructs point-in-time (PIT) `DecisionInput` snapshots for the configured universe over a date range.
2. Runs the existing deterministic `compute_decision()` over those snapshots (zero engine fork).
3. Evaluates outcomes (30/60/90-day forward returns vs SPY).
4. Computes per-signal / per-pillar / per-layer edge metrics.
5. Produces a baseline performance report and a conservative weight-tuning suggestion.

**The Sprint 7 deliverable is `docs/backtest/baseline-YYYY-MM-DD.md`** — a committed report documenting which signals carry edge, which are dead weight, and what weight adjustments are statistically supported.

## 2. Non-goals (YAGNI)

- Transaction costs / slippage / fill modeling. This measures *signal*, not PnL.
- Dynamic position sizing logic.
- Full walk-forward optimization. Only simple train/test split.
- Auto-updating production weights. Optimizer suggests; user applies manually.
- Calibrating pillars that are stub in production (`13f_top_funds`, `congressional_buys`, `analyst_filtered`, `social_zscore`). They stay stub in backtest. The backtest precisely informs the decision of whether to pay for the providers needed to un-stub them.

## 3. Architecture

### 3.1 Module layout

```
src/backtest/
├── __init__.py
├── models.py            # Pydantic: BacktestRun, BacktestSnapshot, BacktestDecision, BacktestOutcome
├── pit_sources.py       # Point-in-time wrappers over existing sources
├── snapshot_builder.py  # Pass 1: build DecisionInput per (ticker, as_of_date)
├── replay.py            # Pass 2: run compute_decision() over snapshots
├── evaluator.py         # Pass 3: compute returns 30/60/90d vs SPY
├── calibration.py       # Edge metrics + weight optimizer
└── report.py            # Generate Markdown + JSON reports

scripts/backtest.py      # CLI (ingest | replay | evaluate | run | calibrate | report)
tests/backtest/          # Mirror of src/backtest/
docs/backtest/           # Committed baseline reports
reports/backtest/<run_id>/  # Per-run outputs (gitignored intermediate JSON)
```

### 3.2 Three-pass pipeline

```
Pass 1 (ingest, slow, 1x)       Pass 2 (replay, fast, iterable)    Pass 3 (evaluate, idempotent)
┌──────────────────────┐        ┌──────────────────────┐           ┌──────────────────────┐
│ snapshot_builder     │   →    │ replay               │     →     │ evaluator            │
│ writes BacktestSnap  │        │ writes BacktestDec   │           │ writes BacktestOutcome│
└──────────────────────┘        └──────────────────────┘           └──────────────────────┘
```

**Key invariant:** Pass 2 reuses `src.scoring.decision_engine.compute_decision()` with no behavioral change in the default path. The backtest reconstructs a `DecisionInput` from the snapshot and the engine cannot tell it is in backtest mode. This guarantees that what we calibrate IS what runs in production.

**Weight injection (small additive change to the engine):** today the layer / pillar weights live as module-level constants in `src/scoring/decision_engine.py` (SPEC §8) and `src/scoring/layer{1,2,3}_*.py`. To allow Pass 2 to iterate over weight configurations without re-ingesting Pass 1, we add an optional `weights_override: WeightsConfig | None = None` keyword argument to `compute_decision()` (and matching kwargs down to layer aggregators). When `None`, behavior is identical to today. When provided, overrides flow through aggregation. This is the only allowed change to the production engine in Sprint 7, and it is gated by tests asserting that `weights_override=None` produces byte-identical output to the current implementation.

### 3.3 Cadence and universe

- **Default cadence:** weekly, Monday 09:00 ET, aligned with the production alert cron (SPEC §13).
- **CLI option:** `--cadence monthly` available for long-range exploratory runs.
- **Universe:** `TIER_1_TICKERS + TIER_2_TICKERS` from `.env`.
- **ETFs (SPY, XLE):** skip Layer 2 pillars (same special handling as production).
- **NU:** flagged for separate sub-analysis (IPO 2021, short history).
- **VIST:** small-cap exception still applies.

## 4. Point-in-time data strategy

**Anti-look-ahead rule:** for a snapshot dated `D`, only data publicly known on or before `D - 1 day` may enter. Each PIT wrapper accepts `(ticker, as_of_date: date)` and returns `None` when no PIT data is available — `snapshot_builder` treats `None` as "signal unavailable on that day" (same path as production source failure). **No imputation, no extrapolation.**

### 4.1 Per-signal PIT strategy

| Signal / Pillar | Source | Strategy | Status |
|---|---|---|---|
| Layer 1 macro (FRED) | FRED ALFRED vintage API | `realtime_start <= D` returns the value as known on `D`, not later revisions. | ok |
| Layer 3 timing (OHLCV) | yfinance | Bars with `close_date < D`. RSI/SMA over window closed at `D-1`. | ok |
| `smart_money.openinsider_cluster` | SEC EDGAR Form 4 | Filter by `acceptedDate <= D`. Reuse `src/sources/sec_edgar.py`. | ok |
| `smart_money.13d_13g` | SEC EDGAR | Same pattern, already integrated. | ok |
| `earnings_momentum.surprise` | FMP `earning-calendar` | Filter by `reportedDate <= D`. Use `surpriseActual` (report snapshot, not later revisions). | ok with caveat |
| `earnings_momentum.eps_revisions` | n/a | **Stub to 0 in backtest.** yfinance has no PIT history; FMP revisions are not snapshotted. Documented limitation. | stub |
| `valuation.pe_ratio` | yfinance + price hist | Reconstruct TTM EPS from PIT earnings + close at `D-1`. | partial |
| `valuation.fwd_pe` | n/a | **Stub.** Consensus estimates not PIT in free providers. | stub |
| `sentiment_contrarian.put_call_ratio` | CBOE public CSV | Daily archive, filter `date < D`. | ok |
| `sentiment_contrarian.google_trends` | pytrends with closed `timeframe` ending `D-1` | ok | ok |
| `smart_money.13f_top_funds` | n/a | Production stub → backtest stub. | stub |
| `smart_money.congressional_buys` | n/a | Production stub → backtest stub. | stub |
| `analyst_filtered` (whole pillar) | n/a | Production stub → backtest stub. | stub |
| `sentiment_contrarian.social_zscore` | n/a | Production stub → backtest stub. | stub |

### 4.2 Data quality tracking

Each `BacktestSnapshot` persists a `data_quality: dict[signal_name, "ok" | "missing" | "stub"]` field. The final report uses this to honestly express coverage: *"calibrated weight X with Y% coverage"* rather than silently treating stubs as zero-signal observations.

## 5. Schema & persistence

Four new Alembic-managed tables, all keyed by `run_id` to isolate runs.

### 5.1 `backtest_runs`

| Column | Type | Notes |
|---|---|---|
| id | UUID PK | |
| started_at | TIMESTAMPTZ | |
| finished_at | TIMESTAMPTZ NULL | |
| date_from | DATE | |
| date_to | DATE | |
| cadence | TEXT | `weekly` \| `monthly` |
| universe | JSONB | List of tickers used |
| weights_version | TEXT | Hash of weights config used |
| engine_version | TEXT | Output of `src.decisions.version.get_app_version()` at run time |
| status | TEXT | `running` \| `completed` \| `failed` |
| notes | TEXT NULL | |

### 5.2 `backtest_snapshots`

| Column | Type | Notes |
|---|---|---|
| id | UUID PK | |
| run_id | UUID FK | |
| ticker | TEXT | |
| as_of_date | DATE | |
| decision_input | JSONB | Full `DecisionInput`, identical shape to production |
| data_quality | JSONB | `{signal_name: "ok"\|"missing"\|"stub"}` |
| built_at | TIMESTAMPTZ | |

Unique constraint: `(run_id, ticker, as_of_date)`.

### 5.3 `backtest_decisions`

| Column | Type | Notes |
|---|---|---|
| id | UUID PK | |
| snapshot_id | UUID FK | |
| run_id | UUID FK | Denormalized for query speed |
| ticker | TEXT | |
| as_of_date | DATE | |
| layer1_score | NUMERIC(4,2) | |
| layer2_score | NUMERIC(4,2) | |
| layer3_score | NUMERIC(4,2) | |
| total_score | NUMERIC(4,2) | |
| action | TEXT | |
| pillars | JSONB | Full pillar breakdown for analysis |
| decided_at | TIMESTAMPTZ | |

### 5.4 `backtest_outcomes`

| Column | Type | Notes |
|---|---|---|
| id | UUID PK | |
| decision_id | UUID FK | |
| run_id | UUID FK | |
| window_days | SMALLINT | 30 \| 60 \| 90 |
| target_date | DATE | |
| price_at_entry | NUMERIC(12,4) | |
| price_at_target | NUMERIC(12,4) NULL | NULL if truncated |
| spy_return | NUMERIC(8,4) NULL | |
| ticker_return | NUMERIC(8,4) NULL | |
| alpha | NUMERIC(8,4) NULL | `ticker_return - spy_return` |
| hit | BOOLEAN NULL | Per `hit_threshold_for_action` (reused) |
| truncated | BOOLEAN | True if `target_date > date_to` |

### 5.5 Rationale: separate tables from production

Production decisions live in DB; production outcomes live in JSONL (deliberate split, see CLAUDE.md). Mixing 2 years × weekly × 13 tickers (≈1300 rows) of synthetic data with real user decisions is noise. `run_id` isolation also enables side-by-side comparison of multiple runs (e.g., different weight configs) without truncation.

### 5.6 Engine drift protection

On run start, the CLI compares `get_app_version()` against the `engine_version` stored in any prior `backtest_runs` row referenced for comparison. If different, the CLI requires `--accept-engine-drift` to avoid silent cross-engine calibration comparisons.

### 5.7 Report storage

Per-run outputs go to `reports/backtest/<run_id>/`:

- `summary.json` — IC per signal, hit rate per pillar, score-bucket maps.
- `report.md` — human-readable, committable.
- `weights_suggested.yaml` — optional optimizer output.

The single committable baseline report is copied to `docs/backtest/baseline-YYYY-MM-DD.md`.

## 6. Calibration & edge analysis

### 6.1 Per-signal metrics → `edge_per_signal.json`

For each signal name (e.g. `smart_money.openinsider_cluster`, `timing.rsi`, `macro.yield_curve`):

| Metric | Formula | Purpose |
|---|---|---|
| IC | Spearman corr between `signal_score` and `forward_return_60d` | Linear predictive power. IC > 0.05 = real signal. |
| Hit rate by sign | % where `sign(signal) == sign(forward_return - spy_return)` | Useful for binary/categorical signals |
| Decile lift | Mean return of top decile − mean return of bottom decile | Captures non-linearities |
| Coverage | % of snapshots where signal is not `stub`/`missing` | Sanity check |
| Stability | std of IC across rolling 6-month sub-periods | Detect regime-dependent signals |

### 6.2 Per-pillar metrics → `edge_per_pillar.json`

Same metric set over aggregated pillar scores. Answers: *"does smart_money predict in aggregate even if some sub-signals don't?"*

### 6.3 Per-layer and decision-level metrics

- IC of `total_score` vs `forward_return_60d` — the north-star metric.
- Per `action` (STRONG_BUY/BUY/HOLD/SELL): mean return, hit rate, alpha vs SPY, simple Sharpe.
- Bucket plot: `total_score` discretized into 10 buckets → mean forward return. Ideally monotonic.

### 6.4 Weight optimizer (suggestion only, no auto-apply)

Two approaches, both produce a suggestion file:

1. **Constrained grid search** — within narrow bands (±0.05 per pillar weight inside its layer), find the combination maximizing `total_score` IC, subject to `Σ weights = 1` per layer.
2. **Ridge regression** — `forward_return_60d ~ score_pillar_1 + ... + score_pillar_n` with strong L2 regularization to prevent overfit on 2 years of data. Normalized coefficients → suggested weights.

Output: `weights_suggested.yaml` plus diff vs current weights. User reviews and decides; nothing auto-applies.

### 6.5 Overfitting guardrails

- **Train/test temporal split** — default: calibrate on first 70% of date range, report out-of-sample on last 30%. Flag `--no-split` for exploratory analysis.
- **Minimum sample size** — pillars with < 50 non-stub observations are reported but excluded from the optimizer.
- **Stability filter** — signals with `std(IC) / mean(IC) > 1.5` are flagged "unstable" in the report.

### 6.6 Baseline report structure (`report.md`)

Fixed sections:

1. Run metadata (range, universe, weights used, `engine_version`).
2. Headline: total_score IC, hit rate per action, aggregate alpha vs SPY.
3. Layer-by-layer breakdown.
4. Pillar-by-pillar table.
5. Top-3 signals by edge / Bottom-3 (deprecation candidates).
6. Coverage matrix (what was calibrated vs left stub).
7. Suggested weights (if optimizer ran) + diff vs current.
8. Known limitations (eps_revisions stub, fwd_pe partial, etc.).

## 7. CLI

`scripts/backtest.py` exposes 6 sub-commands mapping to the 3 passes + analysis:

```bash
# Pass 1: ingest PIT snapshots (slow, run once per range)
python scripts/backtest.py ingest \
    --from 2023-01-01 --to 2024-12-31 \
    --universe tier1,tier2 \
    --cadence weekly \
    --run-name "baseline-2026-05"

# Pass 2: replay decisions over existing snapshots (fast, iterable)
python scripts/backtest.py replay \
    --run-id <uuid> \
    --weights-override path/to/weights.yaml   # optional; defaults to live weights from src/scoring/

# Pass 3: evaluate outcomes (needs forward prices, idempotent)
python scripts/backtest.py evaluate --run-id <uuid>

# All-in-one
python scripts/backtest.py run --from ... --to ... --universe tier1,tier2

# Analysis on completed run
python scripts/backtest.py calibrate --run-id <uuid> [--no-split] [--optimize]
python scripts/backtest.py report --run-id <uuid> --output reports/backtest/<uuid>/
```

**Resumability:** `ingest` checks `(run_id, ticker, as_of_date)` in `backtest_snapshots` before hitting the source. If interrupted by a rate-limit, it resumes from the last persisted snapshot. Same idempotent contract in `evaluate` (checks `(decision_id, window_days)`).

## 8. Error handling

Same policy as production (`AbstractSource` already provides retry + cache + fail-soft):

- **Transient error** → tenacity retry (3 attempts, exponential backoff).
- **Definitive error** (404, malformed) → logged, signal marked `missing` in `data_quality`, snapshot persisted anyway.
- **Source coverage < threshold** (default 80%) at end of run → warning in report, does not block.
- **Never abort the full run for a single failed source** — partial snapshots remain useful.

### 8.1 Rate limits

- SEC EDGAR: 10 req/s hard limit. Local throttle in `pit_sources.sec_edgar_pit`.
- FRED: 120/min. Cache covers it.
- FMP free tier: 250/day. Aggressive DiskCache — historical earnings are immutable and cache forever.

## 9. Testing

Mirror structure in `tests/backtest/`:

| Test file | Type | Validates |
|---|---|---|
| `test_pit_sources.py` | unit + fixtures | Each PIT wrapper with frozen response: filters by `as_of_date`, returns `None` when no data, **does not leak future data** (explicit anti-look-ahead assertion). |
| `test_snapshot_builder.py` | unit | Builds valid `DecisionInput` from mocked sources; handles per-signal `None`. |
| `test_replay.py` | integration | Fixed snapshot → `compute_decision()` → same output as production for that input. Guarantees zero engine fork. |
| `test_evaluator.py` | unit | Correct return/alpha/hit; handles truncated; idempotent. |
| `test_calibration.py` | unit | IC, hit rate, decile lift on synthetic fixtures with known edge (e.g., perfect signal → IC ≈ 1). |
| `test_optimizer.py` | unit | Grid search and ridge produce weights summing to 1 per layer, respecting bands. |
| `test_cli.py` | integration | Resumability: kill mid-run → relaunch → completes without duplication. |

### 9.1 Anti-look-ahead test

Mandatory for every PIT wrapper: fixture with data dated `D+1` must be **excluded** from a snapshot dated `D`. This is checked with an explicit assertion in `test_pit_sources.py`, not implicitly.

### 9.2 Semantic smoke

`tests/integration/test_backtest_smoke.py`: 1 ticker (AAPL as sanity, not in real universe), 3 months, fully mocked sources with realistic data → generates a report and asserts IC > 0 for fixture signals designed to carry edge.

## 10. Open limitations (documented up-front, not deferred surprises)

- `eps_revisions` signal is stub in backtest (no PIT history available without paid provider).
- `valuation.fwd_pe` is stub in backtest (consensus estimates not PIT in free providers).
- `analyst_filtered`, `13f_top_funds`, `congressional_buys`, `social_zscore` remain stub (matches production).
- Calibration runs on max ~2 years of weekly data × 13 tickers (≈1300 obs per signal in the best case). Ridge with strong regularization is mandatory; bootstrap CIs in the report help express uncertainty.
- No transaction-cost / slippage modeling — measures signal, not executable PnL.

## 11. Acceptance criteria

Sprint 7 is "done" when:

1. `python scripts/backtest.py run --from 2023-01-01 --to 2024-12-31 --universe tier1,tier2` produces a complete run end-to-end.
2. Alembic migration for the 4 new tables is committed and applies cleanly.
3. All tests in `tests/backtest/` pass under `ruff + mypy + pytest`.
4. `docs/backtest/baseline-2026-05-DD.md` is committed with all 8 report sections populated.
5. `weights_suggested.yaml` exists (even if the user decides not to apply).
6. Anti-look-ahead test passes for every PIT wrapper.
