"""Sprint 7 backtest CLI.

Six sub-commands wrap the three pipeline passes plus analysis/reporting::

    ingest    run    replay   evaluate    calibrate   report

Resumability: ingest & evaluate consult their tables before doing source
work; killing them mid-run and re-running picks up where they stopped.

Notes:
    * ``_do_evaluate`` adapts ``YFinanceSource.fetch_ohlcv`` (Phase 3 stub)
      to the ``PriceSource`` protocol. Live runs of ``evaluate`` will raise
      ``NotImplementedError`` until that stub is implemented.
    * ``_do_calibrate --optimize`` reads ``layer{1,2,3}_score`` from
      ``BacktestDecisionRow`` rows joined to their 60-day outcomes and
      maximizes Spearman IC over the per-layer weight grid from SPEC §7.
"""

from __future__ import annotations

import asyncio
import dataclasses
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID

import click
import numpy as np
import polars as pl
import structlog
from sqlalchemy import select
from src.backtest.models import BacktestCadence, BacktestRunSpec
from src.backtest.pit_sources import (
    CboePIT,
    FmpEarningsPIT,
    FredPIT,
    GoogleTrendsPIT,
    PITHorizon,
    SecEdgarPIT,
    YFinancePIT,
)
from src.backtest.snapshot_builder import PITBundle
from src.backtest.weights_config import WeightsConfig, load_weights_config
from src.config import settings

logger = structlog.get_logger(__name__)

TIER_MAP: dict[str, list[str]] = {
    "tier1": settings.tier_1_list,
    "tier2": settings.tier_2_list,
}


def _resolve_universe(spec: str) -> list[str]:
    """Expand a comma-separated universe spec into deduped ticker list.

    Tokens matching ``tier1``/``tier2`` expand to the configured lists;
    any other token is treated as a literal ticker (upper-cased).
    """
    out: list[str] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok in TIER_MAP:
            out.extend(TIER_MAP[tok])
        else:
            out.append(tok.upper())
    return list(dict.fromkeys(out))


@click.group()
def cli() -> None:
    """Backtest engine — Sprint 7."""


@cli.command()
@click.option(
    "--from",
    "date_from",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    required=True,
)
@click.option(
    "--to",
    "date_to",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    required=True,
)
@click.option("--universe", default="tier1,tier2", show_default=True)
@click.option(
    "--cadence",
    type=click.Choice(["weekly", "monthly"]),
    default="weekly",
    show_default=True,
)
@click.option("--run-name", default=None)
@click.option("--resume-run-id", default=None)
def ingest(
    date_from: Any,
    date_to: Any,
    universe: str,
    cadence: str,
    run_name: str | None,
    resume_run_id: str | None,
) -> None:
    """Pass 1: build & persist per-snapshot decision inputs."""
    spec = BacktestRunSpec(
        date_from=date_from.date(),
        date_to=date_to.date(),
        cadence=BacktestCadence(cadence),
        universe=_resolve_universe(universe),
        name=run_name,
    )
    rid = asyncio.run(
        _do_ingest(
            spec,
            resume_run_id=UUID(resume_run_id) if resume_run_id else None,
        )
    )
    click.echo(f"run_id={rid}")


@cli.command()
@click.option("--run-id", required=True)
@click.option(
    "--weights-override",
    "weights_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
)
def replay(run_id: str, weights_path: Path | None) -> None:
    """Pass 2: replay ``compute_decision`` over every snapshot."""
    wcfg = load_weights_config(weights_path) if weights_path else None
    asyncio.run(_do_replay(UUID(run_id), weights_override=wcfg))


@cli.command()
@click.option("--run-id", required=True)
def evaluate(run_id: str) -> None:
    """Pass 3: materialize 30/60/90d outcomes from prices."""
    asyncio.run(_do_evaluate(UUID(run_id)))


@cli.command()
@click.option(
    "--from",
    "date_from",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    required=True,
)
@click.option(
    "--to",
    "date_to",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    required=True,
)
@click.option("--universe", default="tier1,tier2", show_default=True)
@click.option(
    "--cadence",
    type=click.Choice(["weekly", "monthly"]),
    default="weekly",
    show_default=True,
)
@click.option(
    "--weights-override",
    "weights_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
)
def run(
    date_from: Any,
    date_to: Any,
    universe: str,
    cadence: str,
    weights_path: Path | None,
) -> None:
    """All-in-one: ingest → replay → evaluate."""
    spec = BacktestRunSpec(
        date_from=date_from.date(),
        date_to=date_to.date(),
        cadence=BacktestCadence(cadence),
        universe=_resolve_universe(universe),
    )
    wcfg = load_weights_config(weights_path) if weights_path else None

    async def _all() -> None:
        rid = await _do_ingest(spec, weights_config=wcfg)
        await _do_replay(rid, weights_override=wcfg)
        await _do_evaluate(rid)
        click.echo(f"run_id={rid}")

    asyncio.run(_all())


@cli.command()
@click.option("--run-id", required=True)
@click.option("--no-split", is_flag=True, default=False)
@click.option("--optimize", is_flag=True, default=False)
def calibrate(run_id: str, no_split: bool, optimize: bool) -> None:
    """Edge analysis + optional layer-weight optimization."""
    asyncio.run(_do_calibrate(UUID(run_id), train_test_split=not no_split, optimize=optimize))


@cli.command()
@click.option("--run-id", required=True)
@click.option("--output", type=click.Path(path_type=Path), required=True)
def report(run_id: str, output: Path) -> None:
    """Render the human-readable Markdown report for ``run_id``."""
    asyncio.run(_do_report(UUID(run_id), output))


# ---- Internal async drivers (kept separate so tests can mock them) ----


def _build_pit_bundle_factory() -> Any:
    """Wire production sources into a PITBundle factory.

    Sources are constructed once and shared across all horizons so each
    source's DiskCache + per-source rate limiter are reused. The factory
    closure then binds a fresh ``PITHorizon`` per as-of date.

    ``OpenInsiderSource`` is intentionally omitted — the backtest reads
    insider activity from SEC Form 4 via ``SecEdgarPIT``.
    """
    # Imported lazily so `pytest --collect-only` and the CLI help text
    # don't trigger source initialization (HTTP clients, caches, etc.).
    from src.sources.cboe import CboeSource
    from src.sources.fmp import FmpSource
    from src.sources.fred import FredSource
    from src.sources.google_trends import GoogleTrendsSource
    from src.sources.sec_edgar import SecEdgarSource
    from src.sources.yfinance_src import YFinanceSource

    fred_src = FredSource()
    yfin_src = YFinanceSource()
    sec_src = SecEdgarSource()
    fmp_src = FmpSource()
    cboe_src = CboeSource()
    gt_src = GoogleTrendsSource()

    def factory(horizon: PITHorizon) -> PITBundle:
        return PITBundle(
            horizon=horizon,
            fred=FredPIT(fred_src, horizon),
            yfin=YFinancePIT(yfin_src, horizon),
            edgar=SecEdgarPIT(sec_src, horizon),
            fmp=FmpEarningsPIT(fmp_src, horizon),
            cboe=CboePIT(cboe_src, horizon),
            google_trends=GoogleTrendsPIT(gt_src, horizon),
        )

    return factory


async def _do_ingest(
    spec: BacktestRunSpec,
    *,
    resume_run_id: UUID | None = None,
    weights_config: WeightsConfig | None = None,
) -> UUID:
    from src.backtest.snapshot_builder import ingest_run
    from src.db.session import session_scope

    factory = _build_pit_bundle_factory()
    async with session_scope() as db:
        meta = await ingest_run(
            spec,
            pit_bundle_factory=factory,
            db=db,
            resume_run_id=resume_run_id,
            weights_config=weights_config,
        )
        return meta.id


async def _do_replay(run_id: UUID, *, weights_override: WeightsConfig | None) -> None:
    from src.backtest.replay import replay_run
    from src.db.session import session_scope

    async with session_scope() as db:
        await replay_run(run_id, db=db, weights_override=weights_override)


async def _do_evaluate(run_id: UUID) -> None:
    from src.backtest.evaluator import evaluate_run
    from src.db.session import session_scope
    from src.sources.yfinance_src import YFinanceSource

    class _ClosePriceSource:
        """Adapter from ``YFinanceSource.fetch_ohlcv`` to ``PriceSource``.

        NOTE: ``YFinanceSource.fetch_ohlcv`` is a Phase 3 stub; live
        ``evaluate`` runs will raise ``NotImplementedError`` until the
        OHLCV fetcher is implemented.
        """

        def __init__(self, yfin: YFinanceSource) -> None:
            self._yfin = yfin

        async def fetch_close(self, ticker: str, on_date: date) -> float | None:
            df = await self._yfin.fetch_ohlcv(ticker, start=on_date, end=on_date)
            if df.is_empty():
                return None
            return float(df["close"][0])

    async with session_scope() as db:
        await evaluate_run(run_id, db=db, price_source=_ClosePriceSource(YFinanceSource()))


def _build_layer_scores_frame(rows: list[Any]) -> tuple[pl.DataFrame, np.ndarray]:
    """Assemble (scores DataFrame, forward alpha array) from joined rows.

    Each row is a ``(BacktestDecisionRow, BacktestOutcomeRow)`` tuple.
    Rows missing any layer score or alpha are dropped pairwise.
    """
    macro: list[float] = []
    selection: list[float] = []
    timing: list[float] = []
    forward: list[float] = []
    for dec, out in rows:
        if dec.layer1_score is None or dec.layer2_score is None or dec.layer3_score is None:
            continue
        if out.ticker_return is None or out.spy_return is None:
            continue
        macro.append(float(dec.layer1_score))
        selection.append(float(dec.layer2_score))
        timing.append(float(dec.layer3_score))
        forward.append(float(out.ticker_return) - float(out.spy_return))
    frame = pl.DataFrame(
        {
            "macro_score": macro,
            "selection_score": selection,
            "timing_score": timing,
        }
    )
    return frame, np.asarray(forward, dtype=float)


async def _enrich_metadata_from_run_row(
    edge: Any,
    run_id: UUID,
    db: Any,
    *,
    extra: dict[str, Any] | None = None,
) -> Any:
    """Inject persisted run-row fields (and optional extras) into ``edge.metadata``.

    ``EdgeReport`` is a frozen dataclass, so we rebuild it via
    ``dataclasses.replace``. ``analyze_run`` only populates ``run_id``,
    ``forward_window``, and ``n_rows`` — without this, Section 1 of the
    rendered markdown reads ``None → None`` / ``weights_version: None``.
    """
    from src.db.models import BacktestRunRow

    run_row = await db.get(BacktestRunRow, run_id)
    enriched: dict[str, Any] = dict(edge.metadata)
    if run_row is not None:
        enriched["date_from"] = run_row.date_from.isoformat()
        enriched["date_to"] = run_row.date_to.isoformat()
        enriched["universe"] = list(run_row.universe)
        enriched["weights_version"] = run_row.weights_version
        enriched["engine_version"] = run_row.engine_version
    if extra:
        enriched.update(extra)
    return dataclasses.replace(edge, metadata=enriched)


async def _do_calibrate(
    run_id: UUID,
    *,
    train_test_split: bool,
    optimize: bool,
) -> None:
    from src.backtest.calibration import analyze_run, suggest_weights_grid
    from src.backtest.report import (
        render_markdown_report,
        write_summary_json,
        write_weights_suggestion_yaml,
    )
    from src.db.models import BacktestDecisionRow, BacktestOutcomeRow
    from src.db.session import session_scope

    out_dir = Path(f"reports/backtest/{run_id}")
    async with session_scope() as db:
        edge = await analyze_run(run_id, db=db, train_test_split=train_test_split)
        write_summary_json(edge, out_dir / "summary.json")

        if not optimize:
            return

        # Join decisions ↔ 60d outcomes and assemble per-layer score arrays.
        joined = list(
            (
                await db.execute(
                    select(BacktestDecisionRow, BacktestOutcomeRow)
                    .join(
                        BacktestOutcomeRow,
                        BacktestOutcomeRow.decision_id == BacktestDecisionRow.id,
                    )
                    .where(
                        BacktestDecisionRow.run_id == run_id,
                        BacktestOutcomeRow.window_days == 60,
                    )
                )
            ).all()
        )
        scores, forward = _build_layer_scores_frame(joined)
        if forward.size == 0:
            click.echo(
                "calibrate: no rows with full (layer1, layer2, layer3, alpha) — skipping --optimize"
            )
            return

        # Per-layer bands from SPEC §7 (Macro 30%, Selection 50%, Timing 20%).
        bands: dict[str, tuple[float, float]] = {
            "macro": (0.20, 0.40),
            "selection": (0.40, 0.60),
            "timing": (0.10, 0.30),
        }
        suggestion = suggest_weights_grid(scores, forward, bands, step=0.05)
        write_weights_suggestion_yaml(suggestion, out_dir / "weights_suggested.yaml")

        # Surface the suggestion immediately: enrich metadata and render
        # report.md alongside summary.json + weights_suggested.yaml so
        # Section 7 reflects what the optimizer chose.
        enriched_edge = await _enrich_metadata_from_run_row(
            edge,
            run_id,
            db,
            extra={"suggested_weights": suggestion},
        )
        report_path = out_dir / "report.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_markdown_report(enriched_edge), encoding="utf-8")


async def _do_report(run_id: UUID, output: Path) -> None:
    from src.backtest.calibration import analyze_run
    from src.backtest.report import render_markdown_report
    from src.db.session import session_scope

    async with session_scope() as db:
        edge = await analyze_run(run_id, db=db)
        enriched_edge = await _enrich_metadata_from_run_row(edge, run_id, db)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_markdown_report(enriched_edge), encoding="utf-8")


if __name__ == "__main__":
    cli()
