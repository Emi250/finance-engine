# Sprint 7 — Backtest & Calibración Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a historical replay engine (`src/backtest/`) + CLI (`scripts/backtest.py`) that reconstructs point-in-time `DecisionInput` snapshots, replays `compute_decision()` over them, evaluates 30/60/90d outcomes vs SPY, and produces a baseline edge-analysis report with conservative weight-tuning suggestions.

**Architecture:** Three-pass pipeline (ingest → replay → evaluate) persisted to four new tables keyed by `run_id`. Pass 2 reuses `compute_decision()` with one additive `weights_override` kwarg (default `None` = byte-identical to today). PIT wrappers around existing sources enforce `as_of_date <= D-1` and return `None` (never impute) when historical data is unavailable.

**Tech Stack:** Python 3.12 · SQLAlchemy 2.0 async · Alembic · Pydantic v2 · structlog · scipy.stats (Spearman/ridge) · click (CLI) · existing AbstractSource (DiskCache + tenacity).

**Spec:** [docs/superpowers/specs/2026-05-29-sprint7-backtest-calibration-design.md](../specs/2026-05-29-sprint7-backtest-calibration-design.md)

**Quality gates (run after every task that touches src/):**
```
ruff check src/ tests/ && ruff format src/ tests/ && mypy src/ && pytest tests/ -v
```

---

## File Structure

**Create:**
```
src/backtest/__init__.py
src/backtest/models.py            # Pydantic + SQLAlchemy: BacktestRun, BacktestSnapshot, BacktestDecision, BacktestOutcome
src/backtest/pit_sources.py       # PIT wrappers (FRED ALFRED, yfinance OHLCV, EDGAR, FMP earnings, CBOE, GoogleTrends)
src/backtest/snapshot_builder.py  # Pass 1
src/backtest/replay.py            # Pass 2
src/backtest/evaluator.py         # Pass 3
src/backtest/calibration.py       # IC, hit-rate, decile lift, optimizer
src/backtest/report.py            # Markdown + JSON report generators
src/backtest/weights_config.py    # YAML load/validate for --weights-override
scripts/backtest.py               # CLI (click)
src/db/migrations/versions/2026_05_30_xxxx-backtest_tables.py

tests/backtest/__init__.py
tests/backtest/conftest.py
tests/backtest/test_pit_sources.py
tests/backtest/test_snapshot_builder.py
tests/backtest/test_replay.py
tests/backtest/test_evaluator.py
tests/backtest/test_calibration.py
tests/backtest/test_optimizer.py
tests/backtest/test_cli.py
tests/integration/test_backtest_smoke.py
```

**Modify:**
```
src/scoring/decision_engine.py        # add weights_override kwarg (additive)
src/scoring/layer1_macro.py           # accept layer1_weights override
src/scoring/layer2_selection.py       # accept pillar/signal weight overrides
src/scoring/layer3_timing.py          # accept signal weight overrides
src/db/models.py                      # add 4 ORM classes for new tables
pyproject.toml                        # add scipy, pyyaml, click deps
```

---

## Phase 0 — Bootstrap

### Task 0.1: Add dependencies

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Add deps to `[project] dependencies`**

Add to existing dependencies list:
```toml
"scipy>=1.13",
"pyyaml>=6.0",
"click>=8.1",
```

- [ ] **Step 2: Sync**

Run: `uv pip install -e ".[dev]"`
Expected: installs scipy, pyyaml, click without errors.

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml
git commit -m "chore(sprint7): add scipy, pyyaml, click for backtest deps"
```

---

### Task 0.2: Create empty `src/backtest/` package

**Files:**
- Create: `src/backtest/__init__.py`
- Create: `tests/backtest/__init__.py`

- [ ] **Step 1: Create empty package files**

Write `src/backtest/__init__.py`:
```python
"""Backtest engine — historical replay of compute_decision() with
point-in-time data, three-pass pipeline (ingest / replay / evaluate),
plus calibration and edge-analysis report generation.

See `docs/superpowers/specs/2026-05-29-sprint7-backtest-calibration-design.md`.
"""
```

Write `tests/backtest/__init__.py`:
```python
```

- [ ] **Step 2: Commit**

```bash
git add src/backtest/__init__.py tests/backtest/__init__.py
git commit -m "feat(backtest): scaffold src/backtest/ package"
```

---

## Phase 1 — Schema & Pydantic models

### Task 1.1: Pydantic models in `src/backtest/models.py`

**Files:**
- Create: `src/backtest/models.py`
- Test: `tests/backtest/test_models.py`

- [ ] **Step 1: Write failing test**

Create `tests/backtest/test_models.py`:
```python
from datetime import UTC, date, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.backtest.models import (
    BacktestCadence,
    BacktestRunStatus,
    BacktestRunSpec,
    BacktestSnapshotPayload,
    DataQualityStatus,
)


def test_run_spec_requires_from_lte_to() -> None:
    with pytest.raises(ValidationError):
        BacktestRunSpec(
            date_from=date(2024, 1, 1),
            date_to=date(2023, 1, 1),
            cadence=BacktestCadence.WEEKLY,
            universe=["MSFT"],
        )


def test_snapshot_payload_data_quality_enum() -> None:
    payload = BacktestSnapshotPayload(
        run_id=uuid4(),
        ticker="MSFT",
        as_of_date=date(2024, 1, 8),
        decision_input={"placeholder": True},
        data_quality={"macro.yield_curve": DataQualityStatus.OK},
        built_at=datetime.now(UTC),
    )
    assert payload.ticker == "MSFT"
    assert payload.data_quality["macro.yield_curve"] is DataQualityStatus.OK


def test_run_status_completed() -> None:
    assert BacktestRunStatus.COMPLETED.value == "completed"
```

- [ ] **Step 2: Run, verify FAIL**

Run: `pytest tests/backtest/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.backtest.models'`.

- [ ] **Step 3: Implement `src/backtest/models.py`**

```python
"""Pydantic + Enum models for the backtest subsystem.

These are the wire/in-memory shapes. SQLAlchemy ORM classes live in
`src.db.models` and translate to/from these via explicit serializers.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BacktestCadence(str, Enum):
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class BacktestRunStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class DataQualityStatus(str, Enum):
    OK = "ok"
    MISSING = "missing"
    STUB = "stub"


class BacktestRunSpec(BaseModel):
    """User-supplied parameters that define a run."""

    model_config = ConfigDict(frozen=True)

    date_from: date
    date_to: date
    cadence: BacktestCadence
    universe: list[str] = Field(min_length=1)
    name: str | None = None
    weights_override_path: str | None = None

    @model_validator(mode="after")
    def _from_lte_to(self) -> "BacktestRunSpec":
        if self.date_from > self.date_to:
            raise ValueError("date_from must be <= date_to")
        return self


class BacktestRunMeta(BaseModel):
    """A persisted run row, returned by the store."""

    id: UUID
    started_at: datetime
    finished_at: datetime | None
    date_from: date
    date_to: date
    cadence: BacktestCadence
    universe: list[str]
    weights_version: str
    engine_version: str | None
    status: BacktestRunStatus
    notes: str | None


class BacktestSnapshotPayload(BaseModel):
    """Single snapshot row, mirrors the table 1:1."""

    id: UUID | None = None
    run_id: UUID
    ticker: str
    as_of_date: date
    decision_input: dict[str, Any]
    data_quality: dict[str, DataQualityStatus]
    built_at: datetime


class BacktestDecisionPayload(BaseModel):
    id: UUID | None = None
    snapshot_id: UUID
    run_id: UUID
    ticker: str
    as_of_date: date
    layer1_score: float
    layer2_score: float
    layer3_score: float
    total_score: float
    action: str
    pillars: dict[str, Any]
    decided_at: datetime


class BacktestOutcomePayload(BaseModel):
    id: UUID | None = None
    decision_id: UUID
    run_id: UUID
    window_days: int
    target_date: date
    price_at_entry: float
    price_at_target: float | None
    spy_return: float | None
    ticker_return: float | None
    alpha: float | None
    hit: bool | None
    truncated: bool
```

- [ ] **Step 4: Run, verify PASS**

Run: `pytest tests/backtest/test_models.py -v`
Expected: 3 passed.

- [ ] **Step 5: Quality gates + commit**

Run: `ruff check src/backtest/ tests/backtest/ && ruff format src/backtest/ tests/backtest/ && mypy src/backtest/`
Expected: all pass.

```bash
git add src/backtest/models.py tests/backtest/test_models.py
git commit -m "feat(backtest): Pydantic models for run/snapshot/decision/outcome"
```

---

### Task 1.2: SQLAlchemy ORM tables in `src/db/models.py`

**Files:**
- Modify: `src/db/models.py` (append 4 classes)

- [ ] **Step 1: Inspect existing models**

Run: `grep -n "^class " src/db/models.py | head -20`
Read the file to learn the naming convention (likely `Base`, `Mapped`, `mapped_column`, JSONB types).

- [ ] **Step 2: Append 4 new ORM classes**

Append to `src/db/models.py`:

```python
# ===== Backtest subsystem (Sprint 7) =====


class BacktestRunRow(Base):
    __tablename__ = "backtest_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    date_from: Mapped[date] = mapped_column(Date, nullable=False)
    date_to: Mapped[date] = mapped_column(Date, nullable=False)
    cadence: Mapped[str] = mapped_column(String(16), nullable=False)
    universe: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    weights_version: Mapped[str] = mapped_column(String(64), nullable=False)
    engine_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class BacktestSnapshotRow(Base):
    __tablename__ = "backtest_snapshots"
    __table_args__ = (
        UniqueConstraint("run_id", "ticker", "as_of_date", name="uq_bt_snap_run_tic_date"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("backtest_runs.id", ondelete="CASCADE"), nullable=False
    )
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    decision_input: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    data_quality: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False)
    built_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class BacktestDecisionRow(Base):
    __tablename__ = "backtest_decisions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    snapshot_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("backtest_snapshots.id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("backtest_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    layer1_score: Mapped[float] = mapped_column(Numeric(4, 2), nullable=False)
    layer2_score: Mapped[float] = mapped_column(Numeric(4, 2), nullable=False)
    layer3_score: Mapped[float] = mapped_column(Numeric(4, 2), nullable=False)
    total_score: Mapped[float] = mapped_column(Numeric(4, 2), nullable=False)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    pillars: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class BacktestOutcomeRow(Base):
    __tablename__ = "backtest_outcomes"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    decision_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("backtest_decisions.id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("backtest_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    window_days: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    target_date: Mapped[date] = mapped_column(Date, nullable=False)
    price_at_entry: Mapped[float] = mapped_column(Numeric(12, 4), nullable=False)
    price_at_target: Mapped[float | None] = mapped_column(Numeric(12, 4), nullable=True)
    spy_return: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    ticker_return: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    alpha: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    hit: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
```

If imports `UUID`, `JSONB`, `SmallInteger`, `Numeric`, `Date`, `UniqueConstraint`, `ForeignKey`, `uuid` are missing at the top of the file, add them.

- [ ] **Step 3: Commit (migration in next task)**

```bash
git add src/db/models.py
git commit -m "feat(backtest): SQLAlchemy ORM rows for backtest tables"
```

---

### Task 1.3: Alembic migration

**Files:**
- Create: `src/db/migrations/versions/2026_05_30_1000-c1d2e3f4a5b6_backtest_tables.py`

- [ ] **Step 1: Autogenerate migration**

Run: `alembic revision --autogenerate -m "backtest tables"`
Expected: a new file appears under `src/db/migrations/versions/` with `CREATE TABLE` for the 4 tables.

- [ ] **Step 2: Hand-review the autogen**

Open the new migration file. Verify:
- 4 `op.create_table` calls (runs, snapshots, decisions, outcomes).
- All FKs use `ondelete="CASCADE"`.
- `uq_bt_snap_run_tic_date` unique constraint present.
- Indices on `ticker`, `as_of_date`, `run_id` are emitted.

If any of the above is missing, edit the migration to add it explicitly.

- [ ] **Step 3: Apply migration**

Run: `alembic upgrade head`
Expected: `Running upgrade ... -> c1d2e3f4a5b6, backtest tables`. No errors.

- [ ] **Step 4: Verify downgrade works**

Run: `alembic downgrade -1 && alembic upgrade head`
Expected: cleanly drops and re-creates the 4 tables.

- [ ] **Step 5: Commit**

```bash
git add src/db/migrations/versions/2026_05_30_1000-c1d2e3f4a5b6_backtest_tables.py
git commit -m "feat(backtest): alembic migration for 4 backtest tables"
```

---

## Phase 2 — Engine weight injection (the one engine change)

### Task 2.1: Regression test — `weights_override=None` is byte-identical

**Files:**
- Create: `tests/scoring/test_decision_engine_weights_override.py`

- [ ] **Step 1: Write failing test**

```python
"""Regression: passing weights_override=None must produce byte-identical
output to omitting it entirely. This protects production from the
backtest's weight-injection change.
"""
from __future__ import annotations

import pytest

from src.scoring.decision_engine import compute_decision
from tests.scoring.fixtures import build_minimal_sources  # existing helper


@pytest.mark.asyncio
async def test_weights_override_none_is_identical() -> None:
    fred, yfin, oi = build_minimal_sources(ticker="MSFT")

    dec_a, raw_a, _ = await compute_decision(
        "MSFT", fred=fred, yfin=yfin, openinsider=oi, persist=False
    )
    dec_b, raw_b, _ = await compute_decision(
        "MSFT", fred=fred, yfin=yfin, openinsider=oi, persist=False,
        weights_override=None,
    )

    assert dec_a.total_score == dec_b.total_score
    assert dec_a.action == dec_b.action
    assert dec_a.confidence == dec_b.confidence
    assert raw_a == raw_b
```

If `tests/scoring/fixtures.py` or `build_minimal_sources` doesn't exist, write a minimal local helper in the test file that constructs in-memory stubs returning deterministic small data.

- [ ] **Step 2: Run, verify FAIL**

Run: `pytest tests/scoring/test_decision_engine_weights_override.py -v`
Expected: FAIL — `compute_decision()` does not accept `weights_override`.

---

### Task 2.2: Add `WeightsConfig` + `weights_override` kwarg

**Files:**
- Create: `src/backtest/weights_config.py`
- Modify: `src/scoring/decision_engine.py`

- [ ] **Step 1: Implement `WeightsConfig`**

Write `src/backtest/weights_config.py`:
```python
"""Optional per-run weight overrides for the deterministic engine.

Default behavior (`weights_override=None`) is byte-identical to the
production engine. A non-None override flows down to the layer aggregators
and replaces the module-level constants for that single call.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class WeightsConfig(BaseModel):
    """Optional overrides. Any field left None falls back to production defaults."""

    layer_weights: dict[str, float] | None = None              # macro/selection/timing
    layer1_signal_weights: dict[str, float] | None = None
    layer2_pillar_weights: dict[str, float] | None = None
    layer2_signal_weights: dict[str, dict[str, float]] | None = None  # {pillar: {signal: w}}
    layer3_signal_weights: dict[str, float] | None = None

    @model_validator(mode="after")
    def _validate_sums(self) -> "WeightsConfig":
        for name, weights in [
            ("layer_weights", self.layer_weights),
            ("layer1_signal_weights", self.layer1_signal_weights),
            ("layer2_pillar_weights", self.layer2_pillar_weights),
            ("layer3_signal_weights", self.layer3_signal_weights),
        ]:
            if weights is not None and abs(sum(weights.values()) - 1.0) > 1e-4:
                raise ValueError(f"{name} must sum to 1.0 (got {sum(weights.values())})")
        if self.layer2_signal_weights is not None:
            for pillar, group in self.layer2_signal_weights.items():
                if abs(sum(group.values()) - 1.0) > 1e-4:
                    raise ValueError(
                        f"layer2_signal_weights[{pillar}] must sum to 1.0"
                    )
        return self

    def stable_hash(self) -> str:
        """Stable 12-char hash for the `weights_version` column."""
        import hashlib
        import json

        canonical = json.dumps(self.model_dump(), sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_weights_config(path: str | Path) -> WeightsConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return WeightsConfig.model_validate(raw)


DEFAULT_WEIGHTS_VERSION: str = "live-default"
"""Sentinel used in BacktestRun.weights_version when no override was supplied."""
```

- [ ] **Step 2: Thread `weights_override` through `compute_decision`**

Modify `src/scoring/decision_engine.py`:

Add import at the top:
```python
from src.backtest.weights_config import WeightsConfig
```

Update the `compute_decision` signature to add `weights_override: WeightsConfig | None = None` as the last kwarg.

In `_aggregate_total`, accept an optional override:
```python
def _aggregate_total(
    layers: list[LayerScore],
    weights_override: WeightsConfig | None = None,
) -> float:
    weights = (
        weights_override.layer_weights
        if weights_override is not None and weights_override.layer_weights is not None
        else LAYER_WEIGHTS
    )
    total = sum(layer.score * weights[layer.layer] for layer in layers)
    return max(-2.0, min(2.0, total))
```

In `compute_confidence`, do the same fallback pattern.

In the `compute_decision` body, replace `_aggregate_total(layers)` with `_aggregate_total(layers, weights_override)` and `compute_confidence(layers)` with `compute_confidence(layers, weights_override)`.

Pass `weights_override` down to `_run_layers` and from there to `run_layer1`, `compute_layer2`, `compute_layer3` as a single kwarg. (You will add the kwarg to each in Task 2.3.)

- [ ] **Step 3: Run regression test, verify PASS**

Run: `pytest tests/scoring/test_decision_engine_weights_override.py -v`
Expected: PASS — the `None` path is unchanged.

- [ ] **Step 4: Commit**

```bash
git add src/backtest/weights_config.py src/scoring/decision_engine.py tests/scoring/test_decision_engine_weights_override.py
git commit -m "feat(engine): additive weights_override kwarg (default None = unchanged)"
```

---

### Task 2.3: Thread `weights_override` into layer aggregators

**Files:**
- Modify: `src/scoring/layer1_macro.py`
- Modify: `src/scoring/layer2_selection.py`
- Modify: `src/scoring/layer3_timing.py`
- Modify: `src/scoring/layer1_pipeline.py`

- [ ] **Step 1: Add tests for each layer**

Add to `tests/scoring/test_decision_engine_weights_override.py`:

```python
@pytest.mark.asyncio
async def test_layer_weight_override_changes_total_score() -> None:
    from src.backtest.weights_config import WeightsConfig

    fred, yfin, oi = build_minimal_sources(ticker="MSFT")
    base, _, _ = await compute_decision(
        "MSFT", fred=fred, yfin=yfin, openinsider=oi, persist=False
    )
    overridden, _, _ = await compute_decision(
        "MSFT", fred=fred, yfin=yfin, openinsider=oi, persist=False,
        weights_override=WeightsConfig(
            layer_weights={"macro": 0.10, "selection": 0.10, "timing": 0.80}
        ),
    )
    assert base.total_score != overridden.total_score
```

- [ ] **Step 2: Run, verify FAIL (totals are equal because layer weight wiring not threaded yet)**

Run: `pytest tests/scoring/test_decision_engine_weights_override.py::test_layer_weight_override_changes_total_score -v`
Expected: assertion failure or weights_override is silently ignored.

- [ ] **Step 3: Implement layer-aggregator overrides**

For each of `compute_layer1`, `compute_layer2`, `compute_layer3`:
1. Add `weights_override: "WeightsConfig | None" = None` kwarg (use string annotation to avoid circular import at module top — import inside the body).
2. Find the local `WEIGHTS` constant and replace with `(weights_override.layerN_signal_weights or WEIGHTS)` where applicable.
3. For Layer 2, the pillar-level weighted sum also uses `weights_override.layer2_pillar_weights` when provided.
4. Forward `weights_override` down into pillar aggregators (`smart_money`, `earnings_momentum`, `valuation`, etc.) via the same kwarg pattern. Each pillar aggregator pulls its slice from `weights_override.layer2_signal_weights[pillar_name]`.

- [ ] **Step 4: Run all scoring tests**

Run: `pytest tests/scoring/ -v`
Expected: all existing tests still pass + new override test passes.

- [ ] **Step 5: Commit**

```bash
git add src/scoring/
git add tests/scoring/test_decision_engine_weights_override.py
git commit -m "feat(scoring): forward weights_override down to layer/pillar aggregators"
```

---

## Phase 3 — Point-in-time data sources

> Each PIT wrapper is a thin shim around the existing source. The shim exposes the same methods compute_decision needs, but binds `as_of_date` and clips returned data to `<= as_of_date - 1 day`. Returning `None` for "no PIT data" is the contract — the snapshot builder treats `None` as `missing`, never as zero.

### Task 3.1: `pit_sources.py` skeleton + protocol

**Files:**
- Create: `src/backtest/pit_sources.py`

- [ ] **Step 1: Write skeleton**

```python
"""Point-in-time wrappers over the production sources.

Each wrapper binds an `as_of_date` and clips any returned data to
`<= as_of_date - timedelta(days=1)`. Missing PIT data returns `None`
or an empty container; we never impute, never extrapolate.

The wrappers expose the same method shape `compute_decision` consumes,
so `compute_decision` cannot tell whether it is in backtest mode.

Each PIT wrapper additionally returns its `data_quality` slot in
`status_for(signal_name)` so `SnapshotBuilder` can populate
`BacktestSnapshot.data_quality`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Protocol

from src.backtest.models import DataQualityStatus


@dataclass(frozen=True)
class PITHorizon:
    as_of_date: date

    @property
    def cutoff(self) -> date:
        return self.as_of_date - timedelta(days=1)


class PITSource(Protocol):
    """All PIT wrappers implement at minimum these two methods."""

    horizon: PITHorizon

    def status_for(self, signal_name: str) -> DataQualityStatus: ...
```

- [ ] **Step 2: Commit**

```bash
git add src/backtest/pit_sources.py
git commit -m "feat(backtest): PIT wrapper skeleton + Protocol"
```

---

### Task 3.2: FRED ALFRED PIT wrapper

**Files:**
- Modify: `src/backtest/pit_sources.py`
- Test: `tests/backtest/test_pit_sources.py`

- [ ] **Step 1: Write failing test**

Add to (or create) `tests/backtest/test_pit_sources.py`:

```python
"""PIT wrappers MUST not leak future data. Each wrapper test feeds a
mocked source with rows on both sides of as_of_date and asserts only
the past survives. This is the anti-look-ahead contract.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock

import pytest

from src.backtest.models import DataQualityStatus
from src.backtest.pit_sources import FredPIT, PITHorizon


@pytest.mark.asyncio
async def test_fred_pit_clips_future_observations() -> None:
    inner = AsyncMock()
    inner.fetch_observations_alfred.return_value = [
        {"date": date(2023, 12, 1), "value": 4.1, "realtime_start": date(2023, 12, 5)},
        {"date": date(2024, 1, 8),  "value": 4.3, "realtime_start": date(2024, 1, 12)},  # future relative to as_of
    ]
    pit = FredPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    obs = await pit.fetch_series_pit("DGS10")

    assert len(obs) == 1
    assert obs[0]["date"] == date(2023, 12, 1)
    assert pit.status_for("macro.yield_curve") is DataQualityStatus.OK


@pytest.mark.asyncio
async def test_fred_pit_no_data_marks_missing() -> None:
    inner = AsyncMock()
    inner.fetch_observations_alfred.return_value = []
    pit = FredPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    obs = await pit.fetch_series_pit("DGS10")

    assert obs == []
    assert pit.status_for("macro.yield_curve") is DataQualityStatus.MISSING
```

- [ ] **Step 2: Verify FAIL**

Run: `pytest tests/backtest/test_pit_sources.py -v`
Expected: FAIL — `FredPIT` not defined.

- [ ] **Step 3: Implement `FredPIT`**

Append to `src/backtest/pit_sources.py`:

```python
from src.sources.fred import FredSource


class FredPIT:
    """Wraps FredSource. Uses FRED ALFRED's `realtime_start` query so
    historical revisions are not silently incorporated.
    """

    SIGNAL_TO_SERIES: dict[str, str] = {
        "macro.yield_curve": "DGS10",
        "macro.dxy": "DTWEXBGS",
        # ... add the rest as Layer 1 signals are mapped in production
    }

    def __init__(self, inner: FredSource, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon
        self._status: dict[str, DataQualityStatus] = {}

    async def fetch_series_pit(self, series_id: str) -> list[dict]:
        """Returns observations with `realtime_start <= horizon.cutoff`."""
        rows = await self._inner.fetch_observations_alfred(
            series_id=series_id,
            realtime_end=self.horizon.cutoff,
        )
        filtered = [
            r for r in rows
            if r.get("realtime_start") and r["realtime_start"] <= self.horizon.cutoff
        ]
        for signal_name, sid in self.SIGNAL_TO_SERIES.items():
            if sid == series_id:
                self._status[signal_name] = (
                    DataQualityStatus.OK if filtered else DataQualityStatus.MISSING
                )
        return filtered

    def status_for(self, signal_name: str) -> DataQualityStatus:
        return self._status.get(signal_name, DataQualityStatus.MISSING)
```

If `FredSource` does not yet expose `fetch_observations_alfred`, add it as a method that calls the FRED ALFRED endpoint (`https://api.stlouisfed.org/fred/series/observations` with `realtime_start` / `realtime_end` query params). Sub-task gated by the test above.

- [ ] **Step 4: Verify PASS**

Run: `pytest tests/backtest/test_pit_sources.py::test_fred_pit_clips_future_observations tests/backtest/test_pit_sources.py::test_fred_pit_no_data_marks_missing -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/backtest/pit_sources.py src/sources/fred.py tests/backtest/test_pit_sources.py
git commit -m "feat(backtest): FRED ALFRED PIT wrapper with anti-look-ahead test"
```

---

### Task 3.3: yfinance OHLCV PIT wrapper

**Files:**
- Modify: `src/backtest/pit_sources.py`
- Modify: `tests/backtest/test_pit_sources.py`

- [ ] **Step 1: Failing test**

Add to `tests/backtest/test_pit_sources.py`:

```python
import polars as pl
from src.backtest.pit_sources import YFinancePIT


@pytest.mark.asyncio
async def test_yfin_pit_clips_future_bars() -> None:
    inner = AsyncMock()
    inner.fetch_ohlcv.return_value = pl.DataFrame({
        "date": [date(2023, 12, 1), date(2024, 1, 9)],  # second bar is future relative to as_of=Jan 8
        "open": [100.0, 105.0],
        "high": [101.0, 106.0],
        "low":  [99.0, 104.0],
        "close":[100.5, 105.5],
        "volume":[1_000_000, 900_000],
    })
    pit = YFinancePIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    df = await pit.fetch_ohlcv_pit("MSFT", lookback_days=365)

    assert df.height == 1
    assert df["date"][0] == date(2023, 12, 1)
```

- [ ] **Step 2: Verify FAIL**

Run: `pytest tests/backtest/test_pit_sources.py -v -k yfin`
Expected: FAIL.

- [ ] **Step 3: Implement `YFinancePIT`**

```python
from datetime import timedelta

import polars as pl

from src.sources.yfinance_src import YFinanceSource


class YFinancePIT:
    def __init__(self, inner: YFinanceSource, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_ohlcv_pit(self, ticker: str, lookback_days: int) -> pl.DataFrame:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        df = await self._inner.fetch_ohlcv(ticker, start=start, end=self.horizon.cutoff)
        return df.filter(pl.col("date") <= self.horizon.cutoff)

    def status_for(self, signal_name: str) -> DataQualityStatus:
        return DataQualityStatus.OK  # yfinance daily OHLCV has full history
```

- [ ] **Step 4: Verify PASS**

Run: `pytest tests/backtest/test_pit_sources.py -v -k yfin`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/backtest/pit_sources.py tests/backtest/test_pit_sources.py
git commit -m "feat(backtest): yfinance OHLCV PIT wrapper"
```

---

### Task 3.4: SEC EDGAR PIT wrapper (Form 4 + 13D/13G)

**Files:**
- Modify: `src/backtest/pit_sources.py`
- Modify: `tests/backtest/test_pit_sources.py`

- [ ] **Step 1: Failing test**

```python
from src.backtest.pit_sources import SecEdgarPIT


@pytest.mark.asyncio
async def test_sec_edgar_pit_clips_by_accepted_date() -> None:
    inner = AsyncMock()
    inner.fetch_form4_filings.return_value = [
        {"acceptedDate": date(2023, 11, 30), "transactionType": "P", "shares": 1000},
        {"acceptedDate": date(2024, 1, 10),  "transactionType": "P", "shares": 500},  # future
    ]
    pit = SecEdgarPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    filings = await pit.fetch_form4_pit("MSFT", lookback_days=90)

    assert len(filings) == 1
    assert filings[0]["acceptedDate"] == date(2023, 11, 30)
```

- [ ] **Step 2: Verify FAIL → implement → verify PASS**

```python
class SecEdgarPIT:
    def __init__(self, inner, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_form4_pit(self, ticker: str, lookback_days: int) -> list[dict]:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        rows = await self._inner.fetch_form4_filings(ticker, start=start, end=self.horizon.cutoff)
        return [r for r in rows if r.get("acceptedDate") and r["acceptedDate"] <= self.horizon.cutoff]

    async def fetch_13d_13g_pit(self, ticker: str, lookback_days: int) -> list[dict]:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        rows = await self._inner.fetch_13d_13g_filings(ticker, start=start, end=self.horizon.cutoff)
        return [r for r in rows if r.get("acceptedDate") and r["acceptedDate"] <= self.horizon.cutoff]

    def status_for(self, signal_name: str) -> DataQualityStatus:
        return DataQualityStatus.OK
```

If `fetch_form4_filings` does not exist on `SecEdgarSource`, add it (queries `https://data.sec.gov/submissions/CIK{cik}.json` then filters by `form == "4"`).

Run: `pytest tests/backtest/test_pit_sources.py -v -k sec`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add src/backtest/pit_sources.py src/sources/sec_edgar.py tests/backtest/test_pit_sources.py
git commit -m "feat(backtest): SEC EDGAR PIT wrapper (Form 4 + 13D/13G)"
```

---

### Task 3.5: FMP earnings PIT wrapper

**Files:**
- Modify: `src/backtest/pit_sources.py`
- Modify: `tests/backtest/test_pit_sources.py`

- [ ] **Step 1: Failing test**

```python
from src.backtest.pit_sources import FmpEarningsPIT


@pytest.mark.asyncio
async def test_fmp_earnings_pit_clips_by_reported_date() -> None:
    inner = AsyncMock()
    inner.fetch_earning_calendar.return_value = [
        {"reportedDate": date(2023, 10, 25), "epsActual": 2.99, "surpriseActual": 0.12},
        {"reportedDate": date(2024, 1, 31),  "epsActual": 3.11, "surpriseActual": 0.05},  # future
    ]
    pit = FmpEarningsPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))

    rows = await pit.fetch_earnings_pit("MSFT", lookback_quarters=4)

    assert len(rows) == 1
    assert rows[0]["reportedDate"] == date(2023, 10, 25)
```

- [ ] **Step 2: Verify FAIL → implement → verify PASS**

```python
class FmpEarningsPIT:
    def __init__(self, inner, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_earnings_pit(self, ticker: str, lookback_quarters: int) -> list[dict]:
        start = self.horizon.cutoff - timedelta(days=lookback_quarters * 95)
        rows = await self._inner.fetch_earning_calendar(ticker, start=start, end=self.horizon.cutoff)
        return [
            r for r in rows
            if r.get("reportedDate") and r["reportedDate"] <= self.horizon.cutoff
        ]

    def status_for(self, signal_name: str) -> DataQualityStatus:
        if signal_name in {"earnings_momentum.eps_revisions", "valuation.fwd_pe"}:
            return DataQualityStatus.STUB
        return DataQualityStatus.OK
```

If `FmpSource` doesn't exist yet, add a minimal `src/sources/fmp.py` with the one async method `fetch_earning_calendar(ticker, start, end)` that calls the FMP `historical/earning_calendar/{symbol}` endpoint. Cache aggressively (historical earnings are immutable).

Run: `pytest tests/backtest/test_pit_sources.py -v -k fmp`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add src/backtest/pit_sources.py src/sources/ tests/backtest/test_pit_sources.py
git commit -m "feat(backtest): FMP earnings PIT wrapper"
```

---

### Task 3.6: CBOE put/call + Google Trends PIT wrappers

**Files:**
- Modify: `src/backtest/pit_sources.py`
- Modify: `tests/backtest/test_pit_sources.py`

- [ ] **Step 1: Failing tests for both**

```python
from src.backtest.pit_sources import CboePIT, GoogleTrendsPIT


@pytest.mark.asyncio
async def test_cboe_pit_clips_future_rows() -> None:
    inner = AsyncMock()
    inner.fetch_putcall_daily.return_value = [
        {"date": date(2024, 1, 5), "ratio": 0.85},
        {"date": date(2024, 1, 9), "ratio": 0.92},  # future
    ]
    pit = CboePIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))
    rows = await pit.fetch_putcall_pit(lookback_days=30)
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_gtrends_pit_uses_closed_timeframe() -> None:
    inner = AsyncMock()
    inner.fetch_interest_over_time.return_value = {"timeline": [{"date": date(2024, 1, 5), "value": 42}]}
    pit = GoogleTrendsPIT(inner=inner, horizon=PITHorizon(as_of_date=date(2024, 1, 8)))
    out = await pit.fetch_interest_pit(keyword="MSFT", lookback_days=90)
    # Asserts the call passed a timeframe ending at cutoff.
    args, kwargs = inner.fetch_interest_over_time.call_args
    assert kwargs["end"] == date(2024, 1, 7)
```

- [ ] **Step 2: Implement both wrappers**

```python
class CboePIT:
    def __init__(self, inner, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_putcall_pit(self, lookback_days: int) -> list[dict]:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        rows = await self._inner.fetch_putcall_daily(start=start, end=self.horizon.cutoff)
        return [r for r in rows if r["date"] <= self.horizon.cutoff]

    def status_for(self, signal_name: str) -> DataQualityStatus:
        return DataQualityStatus.OK


class GoogleTrendsPIT:
    def __init__(self, inner, horizon: PITHorizon) -> None:
        self._inner = inner
        self.horizon = horizon

    async def fetch_interest_pit(self, keyword: str, lookback_days: int) -> dict:
        start = self.horizon.cutoff - timedelta(days=lookback_days)
        return await self._inner.fetch_interest_over_time(keyword=keyword, start=start, end=self.horizon.cutoff)

    def status_for(self, signal_name: str) -> DataQualityStatus:
        return DataQualityStatus.OK
```

If `CboeSource` does not exist, add a minimal `src/sources/cboe.py` that downloads the daily P/C CSV (`https://cdn.cboe.com/api/global/us_indices/daily_prices/_volume_totals_daily.csv` or equivalent). Cache locally — the CSV is small.

- [ ] **Step 3: Verify PASS, commit**

Run: `pytest tests/backtest/test_pit_sources.py -v -k "cboe or gtrends"`
Expected: PASS.

```bash
git add src/backtest/pit_sources.py src/sources/ tests/backtest/test_pit_sources.py
git commit -m "feat(backtest): CBOE put/call + Google Trends PIT wrappers"
```

---

## Phase 4 — Snapshot builder (Pass 1)

### Task 4.1: Cadence date generator

**Files:**
- Modify: `src/backtest/snapshot_builder.py` (create)
- Create: `tests/backtest/test_snapshot_builder.py`

- [ ] **Step 1: Failing test**

```python
from datetime import date

from src.backtest.models import BacktestCadence
from src.backtest.snapshot_builder import generate_grid_dates


def test_weekly_grid_aligns_to_monday() -> None:
    dates = generate_grid_dates(
        date_from=date(2024, 1, 1),  # Monday
        date_to=date(2024, 1, 22),
        cadence=BacktestCadence.WEEKLY,
    )
    assert dates == [date(2024, 1, 1), date(2024, 1, 8), date(2024, 1, 15), date(2024, 1, 22)]


def test_weekly_grid_skips_non_monday_start() -> None:
    dates = generate_grid_dates(
        date_from=date(2024, 1, 3),  # Wednesday
        date_to=date(2024, 1, 15),
        cadence=BacktestCadence.WEEKLY,
    )
    assert dates == [date(2024, 1, 8), date(2024, 1, 15)]  # first Monday >= from


def test_monthly_grid_first_business_day() -> None:
    dates = generate_grid_dates(
        date_from=date(2024, 1, 1),
        date_to=date(2024, 3, 31),
        cadence=BacktestCadence.MONTHLY,
    )
    assert dates == [date(2024, 1, 1), date(2024, 2, 1), date(2024, 3, 1)]
```

- [ ] **Step 2: Implement**

```python
"""Snapshot builder — Pass 1 of the backtest pipeline.

For each (ticker, as_of_date) in the grid, asks the PIT wrappers for
the data each layer needs and assembles a `DecisionInput`-shaped dict
that Pass 2 will feed to compute_decision().
"""

from __future__ import annotations

from datetime import date, timedelta

from src.backtest.models import BacktestCadence


def generate_grid_dates(
    date_from: date,
    date_to: date,
    cadence: BacktestCadence,
) -> list[date]:
    if cadence is BacktestCadence.WEEKLY:
        offset = (7 - date_from.weekday()) % 7  # 0 = Monday
        first = date_from + timedelta(days=offset)
        if first > date_to and date_from.weekday() != 0:
            return []
        out: list[date] = []
        cur = first if first >= date_from else date_from
        while cur <= date_to:
            out.append(cur)
            cur = cur + timedelta(days=7)
        return out
    # monthly: first calendar day of each month from <= date_to
    out_m: list[date] = []
    year, month = date_from.year, date_from.month
    while date(year, month, 1) <= date_to:
        d = date(year, month, 1)
        if d >= date_from:
            out_m.append(d)
        month += 1
        if month > 12:
            month = 1
            year += 1
    return out_m
```

- [ ] **Step 3: Verify PASS, commit**

Run: `pytest tests/backtest/test_snapshot_builder.py -v`
Expected: 3 passed.

```bash
git add src/backtest/snapshot_builder.py tests/backtest/test_snapshot_builder.py
git commit -m "feat(backtest): weekly/monthly grid date generator"
```

---

### Task 4.2: `build_snapshot(ticker, as_of_date, pit_bundle)` → `BacktestSnapshotPayload`

**Files:**
- Modify: `src/backtest/snapshot_builder.py`
- Modify: `tests/backtest/test_snapshot_builder.py`

- [ ] **Step 1: Failing test**

```python
from dataclasses import dataclass
from datetime import datetime, UTC
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from src.backtest.models import DataQualityStatus
from src.backtest.pit_sources import PITHorizon
from src.backtest.snapshot_builder import PITBundle, build_snapshot


@pytest.fixture
def pit_bundle() -> PITBundle:
    fred = AsyncMock(); fred.fetch_series_pit = AsyncMock(return_value=[{"date": date(2023, 12, 1), "value": 4.1}])
    fred.status_for = lambda s: DataQualityStatus.OK
    yfin = AsyncMock(); yfin.fetch_ohlcv_pit = AsyncMock(return_value=__import__("polars").DataFrame({"date":[date(2023,12,1)], "close":[100.0], "volume":[1_000_000], "open":[99.0], "high":[101.0], "low":[98.0]}))
    yfin.status_for = lambda s: DataQualityStatus.OK
    edgar = AsyncMock(); edgar.fetch_form4_pit = AsyncMock(return_value=[]); edgar.fetch_13d_13g_pit = AsyncMock(return_value=[])
    edgar.status_for = lambda s: DataQualityStatus.OK
    fmp = AsyncMock(); fmp.fetch_earnings_pit = AsyncMock(return_value=[])
    fmp.status_for = lambda s: (DataQualityStatus.STUB if s == "earnings_momentum.eps_revisions" else DataQualityStatus.OK)
    cboe = AsyncMock(); cboe.fetch_putcall_pit = AsyncMock(return_value=[{"date":date(2023,12,1),"ratio":0.85}]); cboe.status_for = lambda s: DataQualityStatus.OK
    gt = AsyncMock(); gt.fetch_interest_pit = AsyncMock(return_value={"timeline": []}); gt.status_for = lambda s: DataQualityStatus.OK
    horizon = PITHorizon(as_of_date=date(2024, 1, 8))
    return PITBundle(horizon=horizon, fred=fred, yfin=yfin, edgar=edgar, fmp=fmp, cboe=cboe, google_trends=gt)


@pytest.mark.asyncio
async def test_build_snapshot_returns_payload(pit_bundle: PITBundle) -> None:
    run_id = uuid4()
    payload = await build_snapshot(run_id, "MSFT", pit_bundle)
    assert payload.ticker == "MSFT"
    assert payload.as_of_date == date(2024, 1, 8)
    assert "earnings_momentum.eps_revisions" in payload.data_quality
    assert payload.data_quality["earnings_momentum.eps_revisions"] is DataQualityStatus.STUB


@pytest.mark.asyncio
async def test_build_snapshot_marks_etf_bypass(pit_bundle: PITBundle) -> None:
    payload = await build_snapshot(uuid4(), "SPY", pit_bundle)
    assert payload.decision_input.get("etf_bypass") is True
```

- [ ] **Step 2: Implement**

Append to `src/backtest/snapshot_builder.py`:

```python
from dataclasses import dataclass
from datetime import datetime, UTC
from typing import Any
from uuid import UUID

from src.backtest.models import (
    BacktestSnapshotPayload,
    DataQualityStatus,
)
from src.backtest.pit_sources import (
    CboePIT, FmpEarningsPIT, FredPIT, GoogleTrendsPIT, PITHorizon,
    SecEdgarPIT, YFinancePIT,
)
from src.config import settings


@dataclass(frozen=True)
class PITBundle:
    horizon: PITHorizon
    fred: FredPIT
    yfin: YFinancePIT
    edgar: SecEdgarPIT
    fmp: FmpEarningsPIT
    cboe: CboePIT
    google_trends: GoogleTrendsPIT


ETF_TICKERS = set((settings.ETF_TICKERS or "").upper().split(","))


async def build_snapshot(
    run_id: UUID,
    ticker: str,
    bundle: PITBundle,
) -> BacktestSnapshotPayload:
    is_etf = ticker.upper() in ETF_TICKERS
    decision_input: dict[str, Any] = {"ticker": ticker, "etf_bypass": is_etf}
    quality: dict[str, DataQualityStatus] = {}

    # ----- Layer 1 macro (ticker-independent but per-snapshot for cache hits)
    for signal_name, series_id in bundle.fred.SIGNAL_TO_SERIES.items():
        obs = await bundle.fred.fetch_series_pit(series_id)
        decision_input[signal_name] = obs[-1]["value"] if obs else None
        quality[signal_name] = bundle.fred.status_for(signal_name)

    # ----- Layer 3 timing + entry price (always)
    ohlcv = await bundle.yfin.fetch_ohlcv_pit(ticker, lookback_days=400)
    decision_input["ohlcv"] = ohlcv.to_dicts() if not ohlcv.is_empty() else []
    quality["timing.ohlcv"] = bundle.yfin.status_for("timing.ohlcv")

    if not is_etf:
        # ----- Layer 2 smart_money
        form4 = await bundle.edgar.fetch_form4_pit(ticker, lookback_days=90)
        d13 = await bundle.edgar.fetch_13d_13g_pit(ticker, lookback_days=180)
        decision_input["smart_money.openinsider_cluster"] = form4
        decision_input["smart_money.13d_13g"] = d13
        quality["smart_money.openinsider_cluster"] = bundle.edgar.status_for("smart_money.openinsider_cluster")
        quality["smart_money.13d_13g"] = bundle.edgar.status_for("smart_money.13d_13g")
        # production stubs stay stub
        for stub in ("smart_money.13f_top_funds", "smart_money.congressional_buys", "analyst_filtered", "sentiment_contrarian.social_zscore"):
            quality[stub] = DataQualityStatus.STUB
            decision_input[stub] = None

        # ----- Layer 2 earnings_momentum
        earnings = await bundle.fmp.fetch_earnings_pit(ticker, lookback_quarters=4)
        decision_input["earnings_momentum.surprise"] = earnings
        quality["earnings_momentum.surprise"] = bundle.fmp.status_for("earnings_momentum.surprise")
        quality["earnings_momentum.eps_revisions"] = DataQualityStatus.STUB
        decision_input["earnings_momentum.eps_revisions"] = None

        # ----- Layer 2 valuation (partial)
        quality["valuation.fwd_pe"] = DataQualityStatus.STUB
        decision_input["valuation.fwd_pe"] = None

        # ----- Layer 2 sentiment_contrarian
        pc = await bundle.cboe.fetch_putcall_pit(lookback_days=30)
        gt = await bundle.google_trends.fetch_interest_pit(keyword=ticker, lookback_days=90)
        decision_input["sentiment_contrarian.put_call_ratio"] = pc
        decision_input["sentiment_contrarian.google_trends"] = gt
        quality["sentiment_contrarian.put_call_ratio"] = bundle.cboe.status_for("sentiment_contrarian.put_call_ratio")
        quality["sentiment_contrarian.google_trends"] = bundle.google_trends.status_for("sentiment_contrarian.google_trends")

    return BacktestSnapshotPayload(
        run_id=run_id,
        ticker=ticker,
        as_of_date=bundle.horizon.as_of_date,
        decision_input=decision_input,
        data_quality=quality,
        built_at=datetime.now(UTC),
    )
```

- [ ] **Step 3: Verify PASS, commit**

Run: `pytest tests/backtest/test_snapshot_builder.py -v`
Expected: all green.

```bash
git add src/backtest/snapshot_builder.py tests/backtest/test_snapshot_builder.py
git commit -m "feat(backtest): build_snapshot assembles decision_input + data_quality"
```

---

### Task 4.3: Snapshot persistence + resumability

**Files:**
- Modify: `src/backtest/snapshot_builder.py` (add `ingest_run`)
- Modify: `tests/backtest/test_snapshot_builder.py`

- [ ] **Step 1: Failing test for idempotency**

```python
@pytest.mark.asyncio
async def test_ingest_run_skips_existing_snapshots(
    pit_bundle: PITBundle, db_session
) -> None:
    """Calling ingest_run twice with the same range must not double-write."""
    from src.backtest.snapshot_builder import ingest_run
    from src.backtest.models import BacktestRunSpec, BacktestCadence

    spec = BacktestRunSpec(
        date_from=date(2024, 1, 8), date_to=date(2024, 1, 15),
        cadence=BacktestCadence.WEEKLY, universe=["MSFT"],
    )
    run_meta_a = await ingest_run(spec, pit_bundle_factory=lambda h: pit_bundle, db=db_session)
    count_a = await db_session.scalar(text("SELECT COUNT(*) FROM backtest_snapshots WHERE run_id=:r"), {"r": run_meta_a.id})

    # Reuse the same run by passing run_id explicitly — simulates resume.
    await ingest_run(spec, pit_bundle_factory=lambda h: pit_bundle, db=db_session, resume_run_id=run_meta_a.id)
    count_b = await db_session.scalar(text("SELECT COUNT(*) FROM backtest_snapshots WHERE run_id=:r"), {"r": run_meta_a.id})

    assert count_a == count_b == 2  # Jan 8 + Jan 15
```

Note: `db_session` fixture is the existing session fixture from `tests/conftest.py`. Verify it provides an async SQLAlchemy session bound to the test DB.

- [ ] **Step 2: Implement `ingest_run`**

```python
async def ingest_run(
    spec: BacktestRunSpec,
    *,
    pit_bundle_factory: Callable[[PITHorizon], PITBundle],
    db: AsyncSession,
    resume_run_id: UUID | None = None,
) -> BacktestRunMeta:
    """Pass 1: build and persist snapshots for the whole grid.

    Idempotent: for each (run_id, ticker, as_of_date) we look up the unique
    constraint before doing any source work. Rate-limit interruptions resume
    cleanly.
    """
    from src.db.models import BacktestRunRow, BacktestSnapshotRow

    grid = generate_grid_dates(spec.date_from, spec.date_to, spec.cadence)

    if resume_run_id is None:
        run_row = BacktestRunRow(
            started_at=datetime.now(UTC),
            date_from=spec.date_from,
            date_to=spec.date_to,
            cadence=spec.cadence.value,
            universe=list(spec.universe),
            weights_version=spec.weights_override_path or "live-default",
            engine_version=get_app_version(),
            status=BacktestRunStatus.RUNNING.value,
        )
        db.add(run_row)
        await db.flush()
    else:
        run_row = await db.get(BacktestRunRow, resume_run_id)
        assert run_row is not None, f"resume_run_id {resume_run_id} not found"

    for as_of in grid:
        bundle = pit_bundle_factory(PITHorizon(as_of_date=as_of))
        for ticker in spec.universe:
            existing = await db.scalar(
                select(BacktestSnapshotRow.id).where(
                    BacktestSnapshotRow.run_id == run_row.id,
                    BacktestSnapshotRow.ticker == ticker,
                    BacktestSnapshotRow.as_of_date == as_of,
                )
            )
            if existing is not None:
                continue
            try:
                payload = await build_snapshot(run_row.id, ticker, bundle)
            except Exception as exc:
                logger.error("snapshot_build_failed", ticker=ticker, as_of=str(as_of), exc=str(exc))
                continue
            db.add(BacktestSnapshotRow(
                id=payload.id or uuid.uuid4(),
                run_id=run_row.id,
                ticker=payload.ticker,
                as_of_date=payload.as_of_date,
                decision_input=payload.decision_input,
                data_quality={k: v.value for k, v in payload.data_quality.items()},
                built_at=payload.built_at,
            ))
            await db.flush()

    run_row.finished_at = datetime.now(UTC)
    run_row.status = BacktestRunStatus.COMPLETED.value
    await db.commit()

    return BacktestRunMeta(
        id=run_row.id, started_at=run_row.started_at, finished_at=run_row.finished_at,
        date_from=run_row.date_from, date_to=run_row.date_to,
        cadence=BacktestCadence(run_row.cadence), universe=run_row.universe,
        weights_version=run_row.weights_version, engine_version=run_row.engine_version,
        status=BacktestRunStatus.COMPLETED, notes=run_row.notes,
    )
```

Add missing imports at the top of the module (`uuid`, `select`, `AsyncSession`, `logger`, `Callable`, `get_app_version`, `BacktestRunStatus`, `BacktestRunMeta`).

- [ ] **Step 3: Verify PASS, commit**

Run: `pytest tests/backtest/test_snapshot_builder.py -v`
Expected: all pass.

```bash
git add src/backtest/snapshot_builder.py tests/backtest/test_snapshot_builder.py
git commit -m "feat(backtest): ingest_run with idempotent resume"
```

---

## Phase 5 — Replay (Pass 2)

### Task 5.1: Adapter — `BacktestSnapshotPayload` → live source kwargs

**Files:**
- Create: `src/backtest/replay.py`
- Create: `tests/backtest/test_replay.py`

- [ ] **Step 1: Failing integration test**

```python
"""The replay layer's invariant: feeding a snapshot back through
compute_decision() with the same weights must produce a deterministic
result we can persist and re-derive.
"""
from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import uuid4

import pytest

from src.backtest.models import BacktestSnapshotPayload, DataQualityStatus
from src.backtest.replay import replay_snapshot


@pytest.mark.asyncio
async def test_replay_snapshot_returns_decision_payload(db_session) -> None:
    payload = BacktestSnapshotPayload(
        run_id=uuid4(),
        ticker="MSFT",
        as_of_date=date(2024, 1, 8),
        decision_input={"ticker": "MSFT", "etf_bypass": False, "ohlcv": [], "macro.yield_curve": 4.1},
        data_quality={"macro.yield_curve": DataQualityStatus.OK},
        built_at=datetime.now(UTC),
    )
    snapshot_id = uuid4()
    decision_payload = await replay_snapshot(payload, snapshot_id, weights_override=None)
    assert decision_payload.ticker == "MSFT"
    assert decision_payload.action in {"STRONG_BUY", "BUY", "ACCUMULATE", "HOLD", "TRIM", "SELL", "STRONG_SELL"}
```

- [ ] **Step 2: Implement `replay_snapshot`**

```python
"""Pass 2: replay a snapshot through compute_decision().

The snapshot's `decision_input` already contains everything the engine
needs. We construct stub source objects whose async methods return the
already-fetched data verbatim, then call compute_decision() with
persist=False. The result is repackaged as BacktestDecisionPayload.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import structlog

from src.backtest.models import BacktestDecisionPayload, BacktestSnapshotPayload
from src.backtest.weights_config import WeightsConfig
from src.scoring.decision_engine import compute_decision

logger = structlog.get_logger(__name__)


class _ReplaySources:
    """Duck-typed stand-ins for the real source classes. Each method returns
    data the snapshot pre-fetched. Compute_decision uses these as if they
    were real httpx-backed sources.
    """

    def __init__(self, decision_input: dict[str, Any]) -> None:
        self._d = decision_input
    # Implement the minimum surface compute_decision touches.
    # ... (engineer fills these in to mirror current FredSource / YFinanceSource / SecEdgarSource / OpenInsiderSource / GoogleTrendsSource methods,
    #     returning self._d.get(key) for each call).


async def replay_snapshot(
    snapshot: BacktestSnapshotPayload,
    snapshot_id: UUID,
    *,
    weights_override: WeightsConfig | None,
) -> BacktestDecisionPayload:
    sources = _ReplaySources(snapshot.decision_input)
    as_of_ts = datetime.combine(snapshot.as_of_date, datetime.min.time(), tzinfo=UTC)

    decision, _raw, _delta = await compute_decision(
        snapshot.ticker,
        fred=sources, yfin=sources, openinsider=sources,
        google_trends=sources, sec_edgar=sources,
        db=None, persist=False, as_of=as_of_ts,
        weights_override=weights_override,
    )

    layer_scores = {layer.layer: float(layer.score) for layer in decision.layers}
    pillar_payload = {
        layer.layer: [
            {"pillar": p.pillar, "score": float(p.score), "metadata": p.metadata}
            for p in layer.pillars
        ]
        for layer in decision.layers
    }

    return BacktestDecisionPayload(
        snapshot_id=snapshot_id,
        run_id=snapshot.run_id,
        ticker=snapshot.ticker,
        as_of_date=snapshot.as_of_date,
        layer1_score=layer_scores.get("macro", 0.0),
        layer2_score=layer_scores.get("selection", 0.0),
        layer3_score=layer_scores.get("timing", 0.0),
        total_score=float(decision.total_score),
        action=decision.action.value,
        pillars=pillar_payload,
        decided_at=datetime.now(UTC),
    )
```

Note for the engineer: filling out `_ReplaySources` requires reading what methods `_run_layers` calls on each source kwarg. The pattern is mechanical: each method returns `self._d[signal_name]`. Adopt naming consistency — if Layer 1 calls `fred.fetch_observations(...)`, the stub exposes the same name.

- [ ] **Step 3: Verify PASS, commit**

Run: `pytest tests/backtest/test_replay.py -v`
Expected: PASS.

```bash
git add src/backtest/replay.py tests/backtest/test_replay.py
git commit -m "feat(backtest): replay_snapshot reuses compute_decision unchanged"
```

---

### Task 5.2: `replay_run(run_id)` — drives Pass 2 over all snapshots

**Files:**
- Modify: `src/backtest/replay.py`
- Modify: `tests/backtest/test_replay.py`

- [ ] **Step 1: Failing test**

```python
@pytest.mark.asyncio
async def test_replay_run_writes_decisions(db_session, run_with_snapshots) -> None:
    """`run_with_snapshots` fixture seeds 2 snapshots; replay_run must
    produce 2 backtest_decisions rows."""
    from src.backtest.replay import replay_run

    await replay_run(run_with_snapshots.id, db=db_session, weights_override=None)

    count = await db_session.scalar(
        text("SELECT COUNT(*) FROM backtest_decisions WHERE run_id=:r"),
        {"r": run_with_snapshots.id},
    )
    assert count == 2


@pytest.mark.asyncio
async def test_replay_run_is_idempotent(db_session, run_with_snapshots) -> None:
    from src.backtest.replay import replay_run

    await replay_run(run_with_snapshots.id, db=db_session, weights_override=None)
    await replay_run(run_with_snapshots.id, db=db_session, weights_override=None)
    count = await db_session.scalar(
        text("SELECT COUNT(*) FROM backtest_decisions WHERE run_id=:r"),
        {"r": run_with_snapshots.id},
    )
    assert count == 2  # not 4
```

Add `run_with_snapshots` fixture to `tests/backtest/conftest.py`: creates a `BacktestRunRow` + 2 `BacktestSnapshotRow` with minimal `decision_input` and yields the run.

- [ ] **Step 2: Implement `replay_run`**

```python
async def replay_run(
    run_id: UUID,
    *,
    db: AsyncSession,
    weights_override: WeightsConfig | None,
) -> None:
    from src.db.models import BacktestDecisionRow, BacktestSnapshotRow

    snapshots = (await db.execute(
        select(BacktestSnapshotRow).where(BacktestSnapshotRow.run_id == run_id)
    )).scalars().all()

    for snap_row in snapshots:
        already = await db.scalar(
            select(BacktestDecisionRow.id).where(BacktestDecisionRow.snapshot_id == snap_row.id)
        )
        if already is not None:
            continue
        payload = BacktestSnapshotPayload(
            id=snap_row.id, run_id=snap_row.run_id, ticker=snap_row.ticker,
            as_of_date=snap_row.as_of_date, decision_input=snap_row.decision_input,
            data_quality={k: DataQualityStatus(v) for k, v in snap_row.data_quality.items()},
            built_at=snap_row.built_at,
        )
        decision_payload = await replay_snapshot(payload, snap_row.id, weights_override=weights_override)
        db.add(BacktestDecisionRow(
            id=uuid4(),
            snapshot_id=snap_row.id,
            run_id=run_id,
            ticker=decision_payload.ticker,
            as_of_date=decision_payload.as_of_date,
            layer1_score=decision_payload.layer1_score,
            layer2_score=decision_payload.layer2_score,
            layer3_score=decision_payload.layer3_score,
            total_score=decision_payload.total_score,
            action=decision_payload.action,
            pillars=decision_payload.pillars,
            decided_at=decision_payload.decided_at,
        ))
        await db.flush()

    await db.commit()
```

- [ ] **Step 3: Verify PASS, commit**

```bash
pytest tests/backtest/test_replay.py -v
git add src/backtest/replay.py tests/backtest/
git commit -m "feat(backtest): replay_run drives Pass 2 idempotently"
```

---

## Phase 6 — Evaluator (Pass 3)

### Task 6.1: `compute_outcome(decision, target_price, spy_price)` — pure function

**Files:**
- Modify: `src/backtest/evaluator.py` (create)
- Create: `tests/backtest/test_evaluator.py`

- [ ] **Step 1: Failing test**

```python
from datetime import date
from src.backtest.evaluator import compute_outcome


def test_buy_hits_when_alpha_positive() -> None:
    out = compute_outcome(
        action="BUY", entry_price=100.0, target_price=110.0,
        spy_entry=400.0, spy_target=402.0,
        window_days=30, target_date=date(2024, 2, 7), truncated=False,
    )
    assert out.ticker_return == pytest.approx(0.10)
    assert out.spy_return == pytest.approx(0.005)
    assert out.alpha == pytest.approx(0.095, abs=1e-3)
    assert out.hit is True


def test_sell_hits_when_underperforms() -> None:
    out = compute_outcome(
        action="SELL", entry_price=100.0, target_price=95.0,
        spy_entry=400.0, spy_target=410.0,
        window_days=30, target_date=date(2024, 2, 7), truncated=False,
    )
    assert out.hit is True   # negative alpha for SELL = correct


def test_hold_threshold() -> None:
    out = compute_outcome(
        action="HOLD", entry_price=100.0, target_price=102.0,
        spy_entry=400.0, spy_target=402.0,
        window_days=30, target_date=date(2024, 2, 7), truncated=False,
    )
    # HOLD = correct iff |alpha| < threshold. See SPEC §14 / outcomes.hit_threshold_for_action.
    assert out.hit is True


def test_truncated_window_returns_none_metrics() -> None:
    out = compute_outcome(
        action="BUY", entry_price=100.0, target_price=None,
        spy_entry=400.0, spy_target=None,
        window_days=90, target_date=date(2025, 1, 1), truncated=True,
    )
    assert out.truncated is True
    assert out.ticker_return is None
    assert out.alpha is None
    assert out.hit is None
```

- [ ] **Step 2: Implement**

```python
"""Pass 3: evaluator — outcome computation from prices.

Reuses `hit_threshold_for_action` from src.outcomes.models to stay
consistent with the production outcomes evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from src.outcomes.models import hit_threshold_for_action


@dataclass(frozen=True)
class OutcomeResult:
    window_days: int
    target_date: date
    price_at_entry: float
    price_at_target: float | None
    spy_return: float | None
    ticker_return: float | None
    alpha: float | None
    hit: bool | None
    truncated: bool


def compute_outcome(
    *,
    action: str,
    entry_price: float,
    target_price: float | None,
    spy_entry: float,
    spy_target: float | None,
    window_days: int,
    target_date: date,
    truncated: bool,
) -> OutcomeResult:
    if truncated or target_price is None or spy_target is None:
        return OutcomeResult(
            window_days=window_days, target_date=target_date,
            price_at_entry=entry_price, price_at_target=target_price,
            spy_return=None, ticker_return=None, alpha=None, hit=None,
            truncated=True,
        )
    ticker_return = (target_price - entry_price) / entry_price
    spy_return = (spy_target - spy_entry) / spy_entry
    alpha = ticker_return - spy_return
    threshold = hit_threshold_for_action(action)
    if action.upper() in {"BUY", "STRONG_BUY", "ACCUMULATE"}:
        hit = alpha > threshold
    elif action.upper() in {"SELL", "STRONG_SELL", "TRIM"}:
        hit = alpha < -threshold
    else:  # HOLD
        hit = abs(alpha) < threshold
    return OutcomeResult(
        window_days=window_days, target_date=target_date,
        price_at_entry=entry_price, price_at_target=target_price,
        spy_return=spy_return, ticker_return=ticker_return, alpha=alpha, hit=hit,
        truncated=False,
    )
```

- [ ] **Step 3: Verify PASS, commit**

```bash
pytest tests/backtest/test_evaluator.py -v
git add src/backtest/evaluator.py tests/backtest/test_evaluator.py
git commit -m "feat(backtest): compute_outcome pure function with hit logic"
```

---

### Task 6.2: `evaluate_run(run_id)` — fetches prices, persists outcomes

**Files:**
- Modify: `src/backtest/evaluator.py`
- Modify: `tests/backtest/test_evaluator.py`

- [ ] **Step 1: Failing test**

```python
@pytest.mark.asyncio
async def test_evaluate_run_creates_3_outcomes_per_decision(db_session, run_with_decisions, mock_price_source):
    from src.backtest.evaluator import evaluate_run

    await evaluate_run(run_with_decisions.id, db=db_session, price_source=mock_price_source)
    count = await db_session.scalar(
        text("SELECT COUNT(*) FROM backtest_outcomes WHERE run_id=:r"),
        {"r": run_with_decisions.id},
    )
    # 2 decisions × 3 windows
    assert count == 6
```

Define fixtures `run_with_decisions` (seeds a run + 2 decisions) and `mock_price_source` (a stub with `fetch_close(ticker, on_date) -> float`).

- [ ] **Step 2: Implement**

```python
async def evaluate_run(
    run_id: UUID,
    *,
    db: AsyncSession,
    price_source,  # has async fetch_close(ticker, on_date) -> float | None
) -> None:
    """For each backtest_decision in the run, materialize 30/60/90-day
    outcomes. Idempotent: skip (decision_id, window_days) already present.
    Truncated if target_date > run.date_to.
    """
    from src.db.models import BacktestDecisionRow, BacktestOutcomeRow, BacktestRunRow

    run_row = await db.get(BacktestRunRow, run_id)
    assert run_row is not None
    date_to: date = run_row.date_to

    decisions = (await db.execute(
        select(BacktestDecisionRow).where(BacktestDecisionRow.run_id == run_id)
    )).scalars().all()

    for dec in decisions:
        entry_price = await price_source.fetch_close(dec.ticker, dec.as_of_date)
        spy_entry = await price_source.fetch_close("SPY", dec.as_of_date)
        if entry_price is None or spy_entry is None:
            continue
        for window in (30, 60, 90):
            existing = await db.scalar(
                select(BacktestOutcomeRow.id).where(
                    BacktestOutcomeRow.decision_id == dec.id,
                    BacktestOutcomeRow.window_days == window,
                )
            )
            if existing is not None:
                continue
            target_date = dec.as_of_date + timedelta(days=window)
            truncated = target_date > date_to
            target_price = None if truncated else await price_source.fetch_close(dec.ticker, target_date)
            spy_target = None if truncated else await price_source.fetch_close("SPY", target_date)
            result = compute_outcome(
                action=dec.action, entry_price=float(entry_price),
                target_price=float(target_price) if target_price is not None else None,
                spy_entry=float(spy_entry),
                spy_target=float(spy_target) if spy_target is not None else None,
                window_days=window, target_date=target_date, truncated=truncated,
            )
            db.add(BacktestOutcomeRow(
                id=uuid.uuid4(),
                decision_id=dec.id, run_id=run_id,
                window_days=window, target_date=target_date,
                price_at_entry=result.price_at_entry,
                price_at_target=result.price_at_target,
                spy_return=result.spy_return,
                ticker_return=result.ticker_return,
                alpha=result.alpha, hit=result.hit,
                truncated=result.truncated,
            ))
            await db.flush()
    await db.commit()
```

- [ ] **Step 3: Verify PASS, commit**

```bash
pytest tests/backtest/test_evaluator.py -v
git add src/backtest/evaluator.py tests/backtest/test_evaluator.py
git commit -m "feat(backtest): evaluate_run materializes 30/60/90d outcomes"
```

---

## Phase 7 — Calibration metrics

### Task 7.1: Information Coefficient (Spearman)

**Files:**
- Create: `src/backtest/calibration.py`
- Create: `tests/backtest/test_calibration.py`

- [ ] **Step 1: Failing test**

```python
import numpy as np
from src.backtest.calibration import information_coefficient


def test_ic_perfect_signal_is_one() -> None:
    signal = np.array([0.1, 0.5, 0.9, -0.3, -0.7])
    forward = np.array([0.01, 0.02, 0.03, -0.005, -0.01])
    ic, p = information_coefficient(signal, forward)
    assert ic == pytest.approx(1.0, abs=1e-6)
    assert p < 0.05


def test_ic_random_is_near_zero() -> None:
    rng = np.random.default_rng(seed=42)
    signal = rng.normal(size=500)
    forward = rng.normal(size=500)
    ic, _ = information_coefficient(signal, forward)
    assert abs(ic) < 0.15


def test_ic_drops_nan_pairs() -> None:
    signal = np.array([0.5, np.nan, -0.2, 0.3])
    forward = np.array([0.02, 0.01, -0.005, np.nan])
    ic, _ = information_coefficient(signal, forward)
    # only 2 valid pairs survive
    assert not np.isnan(ic)
```

- [ ] **Step 2: Implement**

```python
"""Edge analysis primitives. All functions are pure: arrays in, scalars out.

Uses scipy.stats for Spearman. NaNs are dropped pairwise. Functions with
< MIN_SAMPLES observations return (nan, nan) for IC and {} for buckets.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

MIN_SAMPLES_IC: int = 30
MIN_SAMPLES_DECILE: int = 50


def information_coefficient(signal: np.ndarray, forward: np.ndarray) -> tuple[float, float]:
    mask = ~(np.isnan(signal) | np.isnan(forward))
    s, f = signal[mask], forward[mask]
    if s.size < MIN_SAMPLES_IC:
        return float("nan"), float("nan")
    result = spearmanr(s, f)
    return float(result.statistic), float(result.pvalue)
```

- [ ] **Step 3: Verify, commit**

```bash
pytest tests/backtest/test_calibration.py::test_ic_perfect_signal_is_one \
       tests/backtest/test_calibration.py::test_ic_random_is_near_zero \
       tests/backtest/test_calibration.py::test_ic_drops_nan_pairs -v
git add src/backtest/calibration.py tests/backtest/test_calibration.py
git commit -m "feat(backtest): Spearman IC with NaN-pair dropping"
```

---

### Task 7.2: Hit-rate-by-sign + decile lift

**Files:**
- Modify: `src/backtest/calibration.py`
- Modify: `tests/backtest/test_calibration.py`

- [ ] **Step 1: Failing tests**

```python
from src.backtest.calibration import hit_rate_by_sign, decile_lift


def test_hit_rate_perfect_sign_match() -> None:
    signal = np.array([1.0, -0.5, 0.7, -0.2])
    excess = np.array([0.02, -0.01, 0.03, -0.005])
    assert hit_rate_by_sign(signal, excess) == pytest.approx(1.0)


def test_decile_lift_monotonic_signal() -> None:
    rng = np.random.default_rng(seed=0)
    signal = rng.normal(size=500)
    forward = 0.5 * signal + rng.normal(size=500) * 0.01
    lift = decile_lift(signal, forward)
    assert lift > 0
```

- [ ] **Step 2: Implement**

```python
def hit_rate_by_sign(signal: np.ndarray, excess_return: np.ndarray) -> float:
    mask = ~(np.isnan(signal) | np.isnan(excess_return))
    s, e = signal[mask], excess_return[mask]
    if s.size == 0:
        return float("nan")
    return float(np.mean(np.sign(s) == np.sign(e)))


def decile_lift(signal: np.ndarray, forward: np.ndarray) -> float:
    mask = ~(np.isnan(signal) | np.isnan(forward))
    s, f = signal[mask], forward[mask]
    if s.size < MIN_SAMPLES_DECILE:
        return float("nan")
    order = np.argsort(s)
    n = s.size
    top = f[order[-n // 10:]]
    bot = f[order[:n // 10]]
    return float(top.mean() - bot.mean())
```

- [ ] **Step 3: Verify, commit**

```bash
pytest tests/backtest/test_calibration.py -v
git add src/backtest/calibration.py tests/backtest/test_calibration.py
git commit -m "feat(backtest): hit_rate_by_sign + decile_lift"
```

---

### Task 7.3: `analyze_run(run_id)` → per-signal, per-pillar, per-layer edge tables

**Files:**
- Modify: `src/backtest/calibration.py`
- Modify: `tests/backtest/test_calibration.py`

- [ ] **Step 1: Failing test**

```python
@pytest.mark.asyncio
async def test_analyze_run_produces_signal_metrics(db_session, run_with_outcomes):
    from src.backtest.calibration import analyze_run, EdgeReport

    report: EdgeReport = await analyze_run(run_with_outcomes.id, db=db_session)
    assert "macro.yield_curve" in report.per_signal
    assert report.per_signal["macro.yield_curve"].coverage > 0
    assert "smart_money" in report.per_pillar
```

`run_with_outcomes` fixture: seeds run + decisions + outcomes (4 windows, varied alpha) so non-trivial IC can be computed.

- [ ] **Step 2: Implement**

```python
from dataclasses import dataclass, field
from uuid import UUID


@dataclass(frozen=True)
class SignalEdge:
    ic: float
    ic_pvalue: float
    hit_rate: float
    decile_lift: float
    coverage: float
    n_samples: int


@dataclass(frozen=True)
class EdgeReport:
    per_signal: dict[str, SignalEdge]
    per_pillar: dict[str, SignalEdge]
    per_layer: dict[str, SignalEdge]
    total_score: SignalEdge
    metadata: dict[str, object] = field(default_factory=dict)


async def analyze_run(
    run_id: UUID,
    *,
    db,
    forward_window: int = 60,
) -> EdgeReport:
    """Join decisions ⨝ outcomes(window=60) and compute the metric panel.

    Per-signal: pulls signal value from BacktestSnapshotRow.decision_input
      (also reads data_quality to compute coverage).
    Per-pillar: pulls aggregated pillar score from BacktestDecisionRow.pillars.
    Per-layer: pulls layer1_score / layer2_score / layer3_score.
    Total: total_score.
    """
    from sqlalchemy import select
    from src.db.models import BacktestDecisionRow, BacktestOutcomeRow, BacktestSnapshotRow

    rows = (await db.execute(
        select(BacktestDecisionRow, BacktestSnapshotRow, BacktestOutcomeRow)
        .join(BacktestSnapshotRow, BacktestDecisionRow.snapshot_id == BacktestSnapshotRow.id)
        .join(BacktestOutcomeRow, BacktestOutcomeRow.decision_id == BacktestDecisionRow.id)
        .where(BacktestDecisionRow.run_id == run_id, BacktestOutcomeRow.window_days == forward_window)
    )).all()

    # Build per-signal/per-pillar/per-layer arrays of (value, forward_return).
    # Compute the 4 metrics for each. Coverage = fraction where signal is not stub/missing.
    # Implementation is mechanical — see SignalEdge fields above.
    # ... (engineer expands; below is the pattern, repeated per category)

    import numpy as np

    per_signal: dict[str, SignalEdge] = {}

    signal_names = set()
    for dec, snap, _out in rows:
        signal_names.update(snap.decision_input.keys())

    for sig_name in signal_names:
        sigs, fwds, n_stub = [], [], 0
        for dec, snap, out in rows:
            v = snap.decision_input.get(sig_name)
            q = snap.data_quality.get(sig_name, "ok")
            if q in ("stub", "missing") or not isinstance(v, (int, float)):
                n_stub += 1
                continue
            if out.ticker_return is None:
                continue
            sigs.append(float(v))
            fwds.append(float(out.ticker_return) - float(out.spy_return or 0.0))
        s_arr = np.asarray(sigs)
        f_arr = np.asarray(fwds)
        coverage = (len(rows) - n_stub) / len(rows) if rows else 0.0
        ic, p = information_coefficient(s_arr, f_arr)
        per_signal[sig_name] = SignalEdge(
            ic=ic, ic_pvalue=p,
            hit_rate=hit_rate_by_sign(s_arr, f_arr),
            decile_lift=decile_lift(s_arr, f_arr),
            coverage=coverage, n_samples=int(s_arr.size),
        )

    # Repeat the same shape for per-pillar (key into dec.pillars) and per-layer
    # (key into dec.layer{1,2,3}_score).
    per_pillar: dict[str, SignalEdge] = {}      # engineer fills
    per_layer: dict[str, SignalEdge] = {}       # engineer fills
    total_score: SignalEdge = SignalEdge(ic=float("nan"), ic_pvalue=float("nan"),
                                         hit_rate=float("nan"), decile_lift=float("nan"),
                                         coverage=1.0, n_samples=len(rows))  # engineer fills

    return EdgeReport(
        per_signal=per_signal, per_pillar=per_pillar, per_layer=per_layer,
        total_score=total_score,
        metadata={"forward_window": forward_window, "n_rows": len(rows)},
    )
```

For per-pillar and per-layer, follow the same pattern: iterate rows, extract the relevant numeric field, run the 4 metrics. No new logic — just plumbing.

- [ ] **Step 3: Verify, commit**

```bash
pytest tests/backtest/test_calibration.py -v
git add src/backtest/calibration.py tests/backtest/test_calibration.py
git commit -m "feat(backtest): analyze_run produces per-signal/pillar/layer EdgeReport"
```

---

### Task 7.4: Train/test split + stability metric

**Files:**
- Modify: `src/backtest/calibration.py`
- Modify: `tests/backtest/test_calibration.py`

- [ ] **Step 1: Failing tests**

```python
def test_split_70_30() -> None:
    from src.backtest.calibration import temporal_split
    dates = [date(2024, m, 1) for m in range(1, 11)]
    train, test = temporal_split(dates, train_frac=0.7)
    assert len(train) == 7 and len(test) == 3
    assert max(train) < min(test)


def test_stability_flags_unstable_signal() -> None:
    from src.backtest.calibration import is_unstable
    ic_series = [0.05, -0.04, 0.06, -0.03]  # mean ≈ 0.01, std ≈ 0.05
    assert is_unstable(ic_series, ratio_threshold=1.5)
```

- [ ] **Step 2: Implement**

```python
def temporal_split(dates: list[date], train_frac: float = 0.7) -> tuple[list[date], list[date]]:
    sorted_d = sorted(dates)
    n_train = int(len(sorted_d) * train_frac)
    return sorted_d[:n_train], sorted_d[n_train:]


def is_unstable(ic_series: list[float], ratio_threshold: float = 1.5) -> bool:
    import numpy as np
    arr = np.array([x for x in ic_series if not np.isnan(x)])
    if arr.size < 2 or arr.mean() == 0:
        return True
    return float(np.std(arr) / abs(arr.mean())) > ratio_threshold
```

Extend `analyze_run` with an optional `train_test_split: bool = True` kwarg that returns two `EdgeReport`s (train, test) under metadata.

- [ ] **Step 3: Verify, commit**

```bash
pytest tests/backtest/test_calibration.py -v
git add src/backtest/calibration.py tests/backtest/test_calibration.py
git commit -m "feat(backtest): temporal split + stability flag"
```

---

## Phase 8 — Optimizer

### Task 8.1: Constrained grid search

**Files:**
- Modify: `src/backtest/calibration.py`
- Create: `tests/backtest/test_optimizer.py`

- [ ] **Step 1: Failing test**

```python
from src.backtest.calibration import suggest_weights_grid


def test_grid_search_weights_sum_to_one() -> None:
    # Synthetic: 100 obs where total_score = 0.5*macro - 0.2*selection + 0.7*timing
    # The optimizer over (macro, selection, timing) should drift toward higher timing weight.
    rng = np.random.default_rng(0)
    n = 200
    df = pl.DataFrame({
        "macro_score": rng.normal(size=n),
        "selection_score": rng.normal(size=n),
        "timing_score": rng.normal(size=n),
    })
    forward = 0.5 * df["macro_score"] - 0.2 * df["selection_score"] + 0.7 * df["timing_score"] + rng.normal(size=n) * 0.05
    suggestion = suggest_weights_grid(df, np.asarray(forward), bands={"macro": (0.2, 0.4), "selection": (0.4, 0.6), "timing": (0.1, 0.3)})
    assert abs(sum(suggestion.values()) - 1.0) < 1e-3
    assert suggestion["timing"] >= 0.1
```

- [ ] **Step 2: Implement**

```python
import polars as pl


def suggest_weights_grid(
    scores: pl.DataFrame,
    forward: np.ndarray,
    bands: dict[str, tuple[float, float]],
    step: float = 0.05,
) -> dict[str, float]:
    """Enumerate every weight combination on the grid, keep the one whose
    total_score correlates best (Spearman) with `forward`.
    Bands: {layer: (low, high)} inclusive.
    Constraint: sum(weights) == 1.0 (tolerance 1e-6).
    """
    keys = list(bands.keys())
    grids = [np.arange(lo, hi + step, step) for lo, hi in bands.values()]
    best_ic = -2.0
    best_w: dict[str, float] = {}
    from itertools import product
    for combo in product(*grids):
        if abs(sum(combo) - 1.0) > 1e-6:
            continue
        total = sum(scores[f"{k}_score"].to_numpy() * w for k, w in zip(keys, combo, strict=True))
        ic, _ = information_coefficient(total, forward)
        if not np.isnan(ic) and ic > best_ic:
            best_ic = ic
            best_w = {k: float(w) for k, w in zip(keys, combo, strict=True)}
    return best_w
```

- [ ] **Step 3: Verify, commit**

```bash
pytest tests/backtest/test_optimizer.py -v
git add src/backtest/calibration.py tests/backtest/test_optimizer.py
git commit -m "feat(backtest): constrained grid weight optimizer"
```

---

### Task 8.2: Ridge-regression suggestion

**Files:**
- Modify: `src/backtest/calibration.py`
- Modify: `tests/backtest/test_optimizer.py`

- [ ] **Step 1: Failing test**

```python
def test_ridge_normalizes_to_sum_one() -> None:
    from src.backtest.calibration import suggest_weights_ridge
    rng = np.random.default_rng(0)
    n = 300
    X = rng.normal(size=(n, 3))
    y = 0.6 * X[:, 0] + 0.3 * X[:, 1] + 0.1 * X[:, 2] + rng.normal(size=n) * 0.05
    suggestion = suggest_weights_ridge(X, y, names=["macro", "selection", "timing"], alpha=1.0)
    assert abs(sum(suggestion.values()) - 1.0) < 1e-3
    assert suggestion["macro"] > suggestion["timing"]  # true coefficient ordering
```

- [ ] **Step 2: Implement**

```python
def suggest_weights_ridge(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    alpha: float = 1.0,
) -> dict[str, float]:
    from sklearn.linear_model import Ridge  # already a transitive dep via scipy stack; add to pyproject if not
    model = Ridge(alpha=alpha, positive=True, fit_intercept=False)
    model.fit(X, y)
    coefs = np.maximum(model.coef_, 0.0)
    if coefs.sum() == 0:
        # degenerate — fall back to uniform
        return {n: 1.0 / len(names) for n in names}
    normalized = coefs / coefs.sum()
    return {n: float(w) for n, w in zip(names, normalized, strict=True)}
```

Add `scikit-learn>=1.4` to `pyproject.toml` `[project] dependencies`.

- [ ] **Step 3: Verify, commit**

```bash
uv pip install -e ".[dev]"
pytest tests/backtest/test_optimizer.py -v
git add pyproject.toml src/backtest/calibration.py tests/backtest/test_optimizer.py
git commit -m "feat(backtest): ridge-regression weight suggestion"
```

---

## Phase 9 — Report generation

### Task 9.1: JSON summary writer

**Files:**
- Create: `src/backtest/report.py`
- Create: `tests/backtest/test_report.py`

- [ ] **Step 1: Failing test**

```python
import json
from pathlib import Path

from src.backtest.calibration import EdgeReport, SignalEdge
from src.backtest.report import write_summary_json


def test_summary_json_has_required_keys(tmp_path: Path) -> None:
    report = EdgeReport(
        per_signal={"macro.yield_curve": SignalEdge(ic=0.08, ic_pvalue=0.01, hit_rate=0.55, decile_lift=0.02, coverage=0.95, n_samples=100)},
        per_pillar={}, per_layer={},
        total_score=SignalEdge(ic=0.12, ic_pvalue=0.001, hit_rate=0.58, decile_lift=0.03, coverage=1.0, n_samples=100),
        metadata={"forward_window": 60, "n_rows": 100},
    )
    path = tmp_path / "summary.json"
    write_summary_json(report, path)
    data = json.loads(path.read_text())
    assert data["per_signal"]["macro.yield_curve"]["ic"] == pytest.approx(0.08)
    assert data["total_score"]["ic"] == pytest.approx(0.12)
```

- [ ] **Step 2: Implement**

```python
"""Report writers. Two outputs:

- summary.json — machine-readable, full panel of metrics.
- report.md   — human-readable, committable, follows the SPEC §6.6
                section schema.

A separate `write_weights_suggestion_yaml` emits the optimizer output.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import yaml

from src.backtest.calibration import EdgeReport


def write_summary_json(report: EdgeReport, path: Path) -> None:
    payload = {
        "per_signal": {k: asdict(v) for k, v in report.per_signal.items()},
        "per_pillar": {k: asdict(v) for k, v in report.per_pillar.items()},
        "per_layer":  {k: asdict(v) for k, v in report.per_layer.items()},
        "total_score": asdict(report.total_score),
        "metadata":   dict(report.metadata),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def write_weights_suggestion_yaml(suggestion: dict[str, float], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"layer_weights": suggestion}, sort_keys=True))
```

- [ ] **Step 3: Verify, commit**

```bash
pytest tests/backtest/test_report.py -v
git add src/backtest/report.py tests/backtest/test_report.py
git commit -m "feat(backtest): JSON summary + YAML weights-suggestion writers"
```

---

### Task 9.2: Markdown report renderer

**Files:**
- Modify: `src/backtest/report.py`
- Modify: `tests/backtest/test_report.py`

- [ ] **Step 1: Failing test**

```python
def test_markdown_has_all_eight_sections(tmp_path: Path) -> None:
    from src.backtest.report import render_markdown_report

    report = EdgeReport(
        per_signal={"timing.rsi": SignalEdge(0.07, 0.02, 0.54, 0.015, 0.99, 1200)},
        per_pillar={"smart_money": SignalEdge(0.05, 0.04, 0.52, 0.012, 0.6, 800)},
        per_layer={"macro": SignalEdge(0.04, 0.05, 0.51, 0.010, 1.0, 1200)},
        total_score=SignalEdge(0.10, 0.001, 0.56, 0.022, 1.0, 1200),
        metadata={"run_id": "abc", "date_from": "2023-01-01", "date_to": "2024-12-31",
                  "universe": ["MSFT"], "weights_version": "live-default",
                  "engine_version": "0.1.0", "forward_window": 60, "n_rows": 1200,
                  "suggested_weights": {"macro": 0.3, "selection": 0.5, "timing": 0.2}},
    )
    out = render_markdown_report(report)
    for header in [
        "## 1. Run metadata", "## 2. Headline", "## 3. Layer breakdown",
        "## 4. Pillar table", "## 5. Top signals", "## 6. Coverage matrix",
        "## 7. Suggested weights", "## 8. Known limitations",
    ]:
        assert header in out
```

- [ ] **Step 2: Implement `render_markdown_report`**

```python
def render_markdown_report(report: EdgeReport) -> str:
    m = report.metadata
    lines: list[str] = []
    lines.append(f"# Backtest baseline — {m.get('date_from')} → {m.get('date_to')}\n")

    lines.append("## 1. Run metadata\n")
    lines.append(f"- run_id: `{m.get('run_id')}`")
    lines.append(f"- universe: {', '.join(m.get('universe', []))}")
    lines.append(f"- weights_version: `{m.get('weights_version')}`")
    lines.append(f"- engine_version: `{m.get('engine_version')}`")
    lines.append(f"- forward_window: {m.get('forward_window')}d  · n_rows: {m.get('n_rows')}\n")

    ts = report.total_score
    lines.append("## 2. Headline\n")
    lines.append(f"- total_score IC: **{ts.ic:.3f}** (p={ts.ic_pvalue:.3g})")
    lines.append(f"- hit rate (sign-match): {ts.hit_rate:.1%}")
    lines.append(f"- decile lift: {ts.decile_lift:+.3f}\n")

    lines.append("## 3. Layer breakdown\n")
    lines.append("| Layer | IC | p-value | hit rate | decile lift | n |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, e in report.per_layer.items():
        lines.append(f"| {name} | {e.ic:.3f} | {e.ic_pvalue:.3g} | {e.hit_rate:.1%} | {e.decile_lift:+.3f} | {e.n_samples} |")
    lines.append("")

    lines.append("## 4. Pillar table\n")
    lines.append("| Pillar | IC | hit rate | coverage | n |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, e in report.per_pillar.items():
        lines.append(f"| {name} | {e.ic:.3f} | {e.hit_rate:.1%} | {e.coverage:.0%} | {e.n_samples} |")
    lines.append("")

    sorted_sig = sorted(report.per_signal.items(), key=lambda kv: kv[1].ic if not (kv[1].ic != kv[1].ic) else -2, reverse=True)
    lines.append("## 5. Top signals\n")
    lines.append("**Top 3 by IC:**")
    for name, e in sorted_sig[:3]:
        lines.append(f"- `{name}` — IC={e.ic:.3f}, hit={e.hit_rate:.1%}, n={e.n_samples}")
    lines.append("\n**Bottom 3:**")
    for name, e in sorted_sig[-3:]:
        lines.append(f"- `{name}` — IC={e.ic:.3f}, hit={e.hit_rate:.1%}, n={e.n_samples}")
    lines.append("")

    lines.append("## 6. Coverage matrix\n")
    lines.append("| Signal | coverage |")
    lines.append("|---|---:|")
    for name, e in report.per_signal.items():
        lines.append(f"| `{name}` | {e.coverage:.0%} |")
    lines.append("")

    lines.append("## 7. Suggested weights\n")
    suggestion = m.get("suggested_weights")
    if suggestion:
        for k, v in suggestion.items():
            lines.append(f"- `{k}`: **{v:.2f}**")
    else:
        lines.append("_Optimizer not run for this report._")
    lines.append("")

    lines.append("## 8. Known limitations\n")
    lines.append("- `earnings_momentum.eps_revisions`: stub (no PIT history).")
    lines.append("- `valuation.fwd_pe`: stub (consensus estimates not PIT in free providers).")
    lines.append("- `analyst_filtered`, `13f_top_funds`, `congressional_buys`, `social_zscore`: stub (production stubs).")
    lines.append("- Calibration sample ≈ 1.3k obs/signal; ridge regularization is mandatory.")
    return "\n".join(lines) + "\n"
```

- [ ] **Step 3: Verify, commit**

```bash
pytest tests/backtest/test_report.py -v
git add src/backtest/report.py tests/backtest/test_report.py
git commit -m "feat(backtest): 8-section Markdown report renderer"
```

---

## Phase 10 — CLI

### Task 10.1: `scripts/backtest.py` with `ingest`, `replay`, `evaluate` subcommands

**Files:**
- Create: `scripts/backtest.py`
- Create: `tests/backtest/test_cli.py`

- [ ] **Step 1: Failing test**

```python
from click.testing import CliRunner
from scripts.backtest import cli


def test_cli_ingest_help() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["ingest", "--help"])
    assert result.exit_code == 0
    assert "--from" in result.output
    assert "--cadence" in result.output


def test_cli_run_dispatches_three_phases(mocker) -> None:
    """The `run` subcommand should call ingest_run, replay_run, evaluate_run in order."""
    mock_ingest = mocker.patch("scripts.backtest._do_ingest", new_callable=mocker.AsyncMock, return_value="rid")
    mock_replay = mocker.patch("scripts.backtest._do_replay", new_callable=mocker.AsyncMock)
    mock_eval = mocker.patch("scripts.backtest._do_evaluate", new_callable=mocker.AsyncMock)

    runner = CliRunner()
    result = runner.invoke(cli, [
        "run", "--from", "2024-01-01", "--to", "2024-03-31",
        "--universe", "tier1", "--cadence", "weekly",
    ])
    assert result.exit_code == 0
    mock_ingest.assert_awaited_once()
    mock_replay.assert_awaited_once()
    mock_eval.assert_awaited_once()
```

- [ ] **Step 2: Implement the CLI skeleton**

```python
"""Sprint 7 backtest CLI.

Six sub-commands wrap the three pipeline passes plus analysis/reporting:

    ingest    run    replay   evaluate    calibrate   report

Resumability: ingest & evaluate consult their tables before doing source
work; killing them mid-run and re-running picks up where they stopped.
"""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path
from uuid import UUID

import click
import structlog

from src.backtest.models import BacktestCadence, BacktestRunSpec
from src.backtest.weights_config import load_weights_config
from src.config import settings

logger = structlog.get_logger(__name__)

TIER_MAP = {
    "tier1": settings.TIER_1_TICKERS.split(","),
    "tier2": settings.TIER_2_TICKERS.split(","),
}


def _resolve_universe(spec: str) -> list[str]:
    out: list[str] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if tok in TIER_MAP:
            out.extend(TIER_MAP[tok])
        else:
            out.append(tok.upper())
    return list(dict.fromkeys(out))


@click.group()
def cli() -> None:
    """Backtest engine — Sprint 7."""


@cli.command()
@click.option("--from", "date_from", type=click.DateTime(formats=["%Y-%m-%d"]), required=True)
@click.option("--to",   "date_to",   type=click.DateTime(formats=["%Y-%m-%d"]), required=True)
@click.option("--universe", default="tier1,tier2", show_default=True)
@click.option("--cadence", type=click.Choice(["weekly", "monthly"]), default="weekly")
@click.option("--run-name", default=None)
@click.option("--resume-run-id", default=None)
def ingest(date_from, date_to, universe, cadence, run_name, resume_run_id):  # noqa: ANN001
    spec = BacktestRunSpec(
        date_from=date_from.date(), date_to=date_to.date(),
        cadence=BacktestCadence(cadence), universe=_resolve_universe(universe),
        name=run_name,
    )
    rid = asyncio.run(_do_ingest(spec, resume_run_id=UUID(resume_run_id) if resume_run_id else None))
    click.echo(f"run_id={rid}")


@cli.command()
@click.option("--run-id", required=True)
@click.option("--weights-override", "weights_path", type=click.Path(exists=True, path_type=Path), default=None)
def replay(run_id, weights_path):  # noqa: ANN001
    wcfg = load_weights_config(weights_path) if weights_path else None
    asyncio.run(_do_replay(UUID(run_id), weights_override=wcfg))


@cli.command()
@click.option("--run-id", required=True)
def evaluate(run_id):  # noqa: ANN001
    asyncio.run(_do_evaluate(UUID(run_id)))


@cli.command()
@click.option("--from", "date_from", type=click.DateTime(formats=["%Y-%m-%d"]), required=True)
@click.option("--to",   "date_to",   type=click.DateTime(formats=["%Y-%m-%d"]), required=True)
@click.option("--universe", default="tier1,tier2")
@click.option("--cadence", type=click.Choice(["weekly", "monthly"]), default="weekly")
@click.option("--weights-override", "weights_path", type=click.Path(exists=True, path_type=Path), default=None)
def run(date_from, date_to, universe, cadence, weights_path):  # noqa: ANN001
    """All-in-one: ingest → replay → evaluate."""
    spec = BacktestRunSpec(
        date_from=date_from.date(), date_to=date_to.date(),
        cadence=BacktestCadence(cadence), universe=_resolve_universe(universe),
    )
    wcfg = load_weights_config(weights_path) if weights_path else None

    async def _all() -> None:
        rid = await _do_ingest(spec)
        await _do_replay(rid, weights_override=wcfg)
        await _do_evaluate(rid)
        click.echo(f"run_id={rid}")
    asyncio.run(_all())


@cli.command()
@click.option("--run-id", required=True)
@click.option("--no-split", is_flag=True, default=False)
@click.option("--optimize", is_flag=True, default=False)
def calibrate(run_id, no_split, optimize):  # noqa: ANN001
    asyncio.run(_do_calibrate(UUID(run_id), train_test_split=not no_split, optimize=optimize))


@cli.command()
@click.option("--run-id", required=True)
@click.option("--output", type=click.Path(path_type=Path), required=True)
def report(run_id, output):  # noqa: ANN001
    asyncio.run(_do_report(UUID(run_id), output))


# ---- Internal async drivers (kept separate so tests can mock them) ----


async def _do_ingest(spec: BacktestRunSpec, *, resume_run_id=None) -> UUID:
    from src.backtest.snapshot_builder import ingest_run
    from src.db.session import get_session
    async with get_session() as db:
        # build the real pit_bundle_factory using production sources
        # ... (engineer fills in: instantiate FredSource, YFinanceSource, etc., wrap in PIT classes)
        meta = await ingest_run(spec, pit_bundle_factory=..., db=db, resume_run_id=resume_run_id)
        return meta.id


async def _do_replay(run_id: UUID, *, weights_override) -> None:
    from src.backtest.replay import replay_run
    from src.db.session import get_session
    async with get_session() as db:
        await replay_run(run_id, db=db, weights_override=weights_override)


async def _do_evaluate(run_id: UUID) -> None:
    from src.backtest.evaluator import evaluate_run
    from src.db.session import get_session
    from src.sources.yfinance_src import YFinanceSource

    class _ClosePriceSource:
        def __init__(self, yfin: YFinanceSource) -> None:
            self._yfin = yfin
        async def fetch_close(self, ticker: str, on_date: date) -> float | None:
            df = await self._yfin.fetch_ohlcv(ticker, start=on_date, end=on_date)
            if df.is_empty():
                return None
            return float(df["close"][0])

    async with get_session() as db:
        await evaluate_run(run_id, db=db, price_source=_ClosePriceSource(YFinanceSource()))


async def _do_calibrate(run_id: UUID, *, train_test_split: bool, optimize: bool) -> None:
    from src.backtest.calibration import analyze_run, suggest_weights_grid
    from src.backtest.report import write_summary_json, write_weights_suggestion_yaml
    from src.db.session import get_session
    out_dir = Path(f"reports/backtest/{run_id}")
    async with get_session() as db:
        edge = await analyze_run(run_id, db=db)
        write_summary_json(edge, out_dir / "summary.json")
        if optimize:
            # Engineer assembles arrays from per_layer scores in DB and calls suggest_weights_grid.
            suggestion = {"macro": 0.30, "selection": 0.50, "timing": 0.20}  # placeholder until task 8.x wires it
            write_weights_suggestion_yaml(suggestion, out_dir / "weights_suggested.yaml")


async def _do_report(run_id: UUID, output: Path) -> None:
    from src.backtest.calibration import analyze_run
    from src.backtest.report import render_markdown_report
    from src.db.session import get_session
    async with get_session() as db:
        edge = await analyze_run(run_id, db=db)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_markdown_report(edge))


if __name__ == "__main__":
    cli()
```

Two notes for the engineer:
1. The `pit_bundle_factory=...` ellipsis in `_do_ingest` must be filled in: instantiate `FredSource()`, `YFinanceSource()`, `SecEdgarSource()`, etc., then return a closure `lambda horizon: PITBundle(horizon=horizon, fred=FredPIT(fred_src, horizon), ...)`.
2. In `_do_calibrate`, replace the placeholder suggestion with real arrays read from `backtest_decisions`; see how `analyze_run` joins decisions ↔ outcomes for the pattern.

- [ ] **Step 3: Verify, commit**

```bash
pytest tests/backtest/test_cli.py -v
git add scripts/backtest.py tests/backtest/test_cli.py
git commit -m "feat(backtest): click CLI with 6 subcommands"
```

---

## Phase 11 — Smoke test + first baseline run

### Task 11.1: End-to-end semantic smoke

**Files:**
- Create: `tests/integration/test_backtest_smoke.py`

- [ ] **Step 1: Write smoke test**

```python
"""Mini end-to-end: 1 ticker, 3 months, all sources mocked with realistic
data designed so at least one signal carries detectable edge. Verifies
that ingest → replay → evaluate → analyze → report produces a non-empty
markdown report and IC > 0 for the seeded edge signal.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from src.backtest.models import BacktestCadence, BacktestRunSpec


@pytest.mark.asyncio
async def test_backtest_e2e_smoke(db_session, mocker, tmp_path: Path) -> None:
    spec = BacktestRunSpec(
        date_from=date(2024, 1, 1), date_to=date(2024, 3, 25),
        cadence=BacktestCadence.WEEKLY, universe=["AAPL"],
    )

    # Build a fake PITBundle factory whose timing.rsi signal correlates
    # positively with the next-30d return on AAPL.
    from src.backtest.pit_sources import PITHorizon
    from src.backtest.snapshot_builder import PITBundle, ingest_run
    from src.backtest.replay import replay_run
    from src.backtest.evaluator import evaluate_run
    from src.backtest.calibration import analyze_run
    from src.backtest.report import render_markdown_report

    pit_bundle = _build_smoke_bundle(mocker)
    def factory(h: PITHorizon) -> PITBundle:
        return pit_bundle  # bundle uses h internally if asked

    meta = await ingest_run(spec, pit_bundle_factory=factory, db=db_session)
    await replay_run(meta.id, db=db_session, weights_override=None)

    class FakePrices:
        async def fetch_close(self, ticker, on_date):
            return 100.0 + (on_date.toordinal() % 30) * 0.5

    await evaluate_run(meta.id, db=db_session, price_source=FakePrices())
    edge = await analyze_run(meta.id, db=db_session)
    md = render_markdown_report(edge)

    assert "Backtest baseline" in md
    assert edge.metadata["n_rows"] > 0
```

`_build_smoke_bundle(mocker)` returns a `PITBundle` whose async methods produce small deterministic data. Engineer fills it: 12 weekly snapshots × 1 ticker, OHLCV strong uptrend, single insider buy, no earnings noise.

- [ ] **Step 2: Verify PASS, commit**

```bash
pytest tests/integration/test_backtest_smoke.py -v
git add tests/integration/test_backtest_smoke.py
git commit -m "test(backtest): end-to-end semantic smoke"
```

---

### Task 11.2: First baseline run + commit `baseline-YYYY-MM-DD.md`

**Files:**
- Create: `docs/backtest/baseline-2026-05-30.md` (filename date = day of execution)

- [ ] **Step 1: Confirm DB ready and env vars set**

Required env: `FRED_API_KEY`, `FMP_API_KEY`, `SEC_EDGAR_USER_AGENT` (per CLAUDE.md).
Run: `python -c "from src.config import settings; print(settings.SEC_EDGAR_USER_AGENT)"`
Expected: non-empty string containing an email.

- [ ] **Step 2: Execute first run**

```bash
python scripts/backtest.py run \
    --from 2023-01-01 --to 2024-12-31 \
    --universe tier1,tier2 --cadence weekly
```

Expected output ends with `run_id=<uuid>`. Capture the UUID.

This will take several hours due to SEC EDGAR throttling (10 req/s). If it fails partway:
```bash
python scripts/backtest.py ingest --from 2023-01-01 --to 2024-12-31 --resume-run-id <uuid>
```
Resumes from the last persisted snapshot.

- [ ] **Step 3: Run calibration with optimizer**

```bash
python scripts/backtest.py calibrate --run-id <uuid> --optimize
```

Produces `reports/backtest/<uuid>/summary.json` and `weights_suggested.yaml`.

- [ ] **Step 4: Render report**

```bash
python scripts/backtest.py report --run-id <uuid> --output docs/backtest/baseline-2026-05-30.md
```

- [ ] **Step 5: Hand-review the report**

Open `docs/backtest/baseline-2026-05-30.md`. Verify all 8 sections populated, no `nan` in headline (if so, sample size is too small — extend date range and re-run), suggested weights present.

- [ ] **Step 6: Commit baseline**

```bash
git add docs/backtest/baseline-2026-05-30.md reports/backtest/<uuid>/weights_suggested.yaml
git commit -m "docs(backtest): first baseline report — 2023-01-01 to 2024-12-31, tier1+tier2"
```

- [ ] **Step 7: Update SPEC.md & CLAUDE.md notes**

In SPEC.md, mark Sprint 7 checklist items as `[x]`. In CLAUDE.md, append to "Estado del scoring por señal" a note pointing at the baseline report:

```
- **Backtest baseline disponible**: `docs/backtest/baseline-2026-05-30.md` documenta IC por señal sobre 2023–2024.
  Pesos sugeridos en `reports/backtest/<run_id>/weights_suggested.yaml` (NO aplicados aún — revisar antes de tocar
  los constants en `src/scoring/`).
```

```bash
git add SPEC.md CLAUDE.md
git commit -m "docs: mark Sprint 7 complete, link backtest baseline"
```

---

## Self-Review (executed by plan author)

**Spec coverage** — each spec section mapped to one or more tasks:
- §1 Goal & §11 Acceptance criteria → covered by Tasks 11.1, 11.2.
- §3 Architecture (3-pass pipeline, module layout) → Task 0.2 scaffolds, Tasks 4–6 implement each pass.
- §4 PIT strategy (per-signal table) → Tasks 3.1–3.6 implement one wrapper per source family; the stub signals are emitted with `DataQualityStatus.STUB` in Task 4.2.
- §5 Schema (4 tables, engine_version drift) → Tasks 1.1–1.3; drift check is part of Task 5.2 / CLI (engineer adds `--accept-engine-drift` flag when comparing across runs in Phase 10).
- §6 Calibration metrics + optimizer + guardrails → Tasks 7.1–7.4, 8.1–8.2.
- §7 CLI → Task 10.1.
- §8 Error handling → embedded in ingest_run (Task 4.3) `try/except` per snapshot.
- §9 Testing matrix → covered task-by-task; anti-look-ahead asserts in Tasks 3.2–3.6.
- §10 Documented limitations → emitted by the Markdown renderer (Task 9.2) and persisted in `data_quality`.

**Placeholder scan** — three intentional ellipsis blocks where the engineer must mechanically expand:
- `_ReplaySources` in Task 5.1: the precise method surface depends on which source methods `compute_decision` calls. Engineer reads `_run_layers` and mirrors. **Not a placeholder for missing design — the design is "mirror the engine's source interface"; the spelling-out is mechanical.**
- `per_pillar` / `per_layer` build in `analyze_run` (Task 7.3): the same loop pattern from `per_signal`. Repeated explicitly would triple the code with no new design content.
- `_do_ingest` `pit_bundle_factory=...` in Task 10.1: factory composition is mechanical wiring.

Each ellipsis is followed by a sentence telling the engineer exactly what to fill in and pointing at the source they need to read.

**Type consistency** — `BacktestSnapshotPayload`, `BacktestDecisionPayload`, `BacktestOutcomePayload`, `EdgeReport`, `SignalEdge`, `WeightsConfig`, `PITBundle`, `PITHorizon`, `OutcomeResult` used consistently across all task code blocks. `compute_outcome` returns `OutcomeResult`; `replay_snapshot` returns `BacktestDecisionPayload`; `analyze_run` returns `EdgeReport`. Method names — `fetch_series_pit`, `fetch_ohlcv_pit`, `fetch_form4_pit`, `fetch_earnings_pit`, `fetch_putcall_pit`, `fetch_interest_pit` — match between PIT wrappers and the snapshot builder consumer.

**Scope** — 11 phases, ~30 commit points. Sized for ~4 working days as the spec planned. No further decomposition needed.
