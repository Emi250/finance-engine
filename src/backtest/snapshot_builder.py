"""Snapshot builder — Pass 1 of the backtest pipeline.

For each (ticker, as_of_date) in the grid, ask the PIT wrappers for
the data each layer needs and assemble a `DecisionInput`-shaped dict
that Pass 2 will feed back through `compute_decision()`.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.backtest.models import (
    BacktestCadence,
    BacktestRunMeta,
    BacktestRunSpec,
    BacktestRunStatus,
    BacktestSnapshotPayload,
    DataQualityStatus,
)
from src.backtest.pit_sources import (
    CboePIT,
    FmpEarningsPIT,
    FredPIT,
    GoogleTrendsPIT,
    PITHorizon,
    SecEdgarPIT,
    YFinancePIT,
)
from src.backtest.weights_config import DEFAULT_WEIGHTS_VERSION, WeightsConfig
from src.config import settings
from src.decisions.version import get_app_version

logger = structlog.get_logger(__name__)


def _json_safe(obj: Any) -> Any:
    """Recursively convert date/datetime values to ISO strings so the
    snapshot's `decision_input` round-trips through SQLite's JSON column
    (Postgres JSONB handles this natively, but the test fixture is SQLite).
    """
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    return obj


def generate_grid_dates(
    date_from: date,
    date_to: date,
    cadence: BacktestCadence,
) -> list[date]:
    """Generate the list of as-of dates that drive the backtest grid.

    - WEEKLY → aligns to Monday (weekday() == 0). If `date_from` is itself
      a Monday it is included; otherwise the first Monday on or after
      `date_from` is the starting point.
    - MONTHLY → first calendar day of every month within the range.
    """
    if cadence is BacktestCadence.WEEKLY:
        offset = (7 - date_from.weekday()) % 7  # 0 if already Monday
        first = date_from + timedelta(days=offset)
        out: list[date] = []
        cur = first
        while cur <= date_to:
            out.append(cur)
            cur = cur + timedelta(days=7)
        return out

    # monthly: first calendar day of each month inside [date_from, date_to]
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


@dataclass(frozen=True)
class PITBundle:
    """All PIT wrappers needed to build a single snapshot.

    Created once per as-of date (the horizon is shared) and passed into
    `build_snapshot` for every ticker on that date.
    """

    horizon: PITHorizon
    fred: FredPIT
    yfin: YFinancePIT
    edgar: SecEdgarPIT
    fmp: FmpEarningsPIT
    cboe: CboePIT
    google_trends: GoogleTrendsPIT


ETF_TICKERS: set[str] = {t.upper() for t in settings.etf_list}


async def build_snapshot(
    run_id: UUID,
    ticker: str,
    bundle: PITBundle,
) -> BacktestSnapshotPayload:
    """Assemble one `BacktestSnapshotPayload` for `(ticker, bundle.horizon)`.

    ETFs (per `settings.etf_list`) skip the smart-money / earnings /
    valuation / sentiment pillars and go straight to macro + timing.
    """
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
        # ----- Layer 2 smart_money (Form 4 + 13D/13G)
        form4 = await bundle.edgar.fetch_form4_pit(ticker, lookback_days=90)
        d13 = await bundle.edgar.fetch_13d_13g_pit(ticker, lookback_days=180)
        decision_input["smart_money.openinsider_cluster"] = form4
        decision_input["smart_money.13d_13g"] = d13
        quality["smart_money.openinsider_cluster"] = bundle.edgar.status_for(
            "smart_money.openinsider_cluster"
        )
        quality["smart_money.13d_13g"] = bundle.edgar.status_for("smart_money.13d_13g")
        # Production stubs stay stub (no PIT source yet).
        for stub in (
            "smart_money.13f_top_funds",
            "smart_money.congressional_buys",
            "analyst_filtered",
            "sentiment_contrarian.social_zscore",
        ):
            quality[stub] = DataQualityStatus.STUB
            decision_input[stub] = None

        # ----- Layer 2 earnings_momentum
        earnings = await bundle.fmp.fetch_earnings_pit(ticker, lookback_quarters=4)
        decision_input["earnings_momentum.surprise"] = earnings
        quality["earnings_momentum.surprise"] = bundle.fmp.status_for("earnings_momentum.surprise")
        quality["earnings_momentum.eps_revisions"] = DataQualityStatus.STUB
        decision_input["earnings_momentum.eps_revisions"] = None

        # ----- Layer 2 valuation (partial: fwd P/E stays stub until FMP wired up)
        quality["valuation.fwd_pe"] = DataQualityStatus.STUB
        decision_input["valuation.fwd_pe"] = None

        # ----- Layer 2 sentiment_contrarian
        pc = await bundle.cboe.fetch_putcall_pit(lookback_days=30)
        gt = await bundle.google_trends.fetch_interest_pit(keyword=ticker, lookback_days=90)
        decision_input["sentiment_contrarian.put_call_ratio"] = pc
        decision_input["sentiment_contrarian.google_trends"] = gt
        quality["sentiment_contrarian.put_call_ratio"] = bundle.cboe.status_for(
            "sentiment_contrarian.put_call_ratio"
        )
        quality["sentiment_contrarian.google_trends"] = bundle.google_trends.status_for(
            "sentiment_contrarian.google_trends"
        )

    return BacktestSnapshotPayload(
        run_id=run_id,
        ticker=ticker,
        as_of_date=bundle.horizon.as_of_date,
        decision_input=decision_input,
        data_quality=quality,
        built_at=datetime.now(UTC),
    )


async def ingest_run(
    spec: BacktestRunSpec,
    *,
    pit_bundle_factory: Callable[[PITHorizon], PITBundle],
    db: AsyncSession,
    resume_run_id: UUID | None = None,
    weights_config: WeightsConfig | None = None,
) -> BacktestRunMeta:
    """Pass 1: build and persist snapshots for the whole grid.

    Idempotent: for each `(run_id, ticker, as_of_date)` we look up the
    unique constraint before doing any source work. Rate-limit
    interruptions resume cleanly when called again with `resume_run_id`.

    ``weights_version`` is set to ``weights_config.stable_hash()`` when a
    parsed override is supplied, otherwise ``DEFAULT_WEIGHTS_VERSION``
    ("live-default"). This keeps the audit column deterministic (a hash,
    never a filesystem path).
    """
    from src.db.models import BacktestRunRow, BacktestSnapshotRow

    grid = generate_grid_dates(spec.date_from, spec.date_to, spec.cadence)

    weights_version = (
        weights_config.stable_hash() if weights_config is not None else DEFAULT_WEIGHTS_VERSION
    )

    if resume_run_id is None:
        run_row = BacktestRunRow(
            started_at=datetime.now(UTC),
            date_from=spec.date_from,
            date_to=spec.date_to,
            cadence=spec.cadence.value,
            universe=list(spec.universe),
            weights_version=weights_version,
            engine_version=get_app_version(),
            status=BacktestRunStatus.RUNNING.value,
        )
        db.add(run_row)
        await db.flush()
    else:
        fetched = await db.get(BacktestRunRow, resume_run_id)
        if fetched is None:
            raise ValueError(f"resume_run_id {resume_run_id} not found")
        run_row = fetched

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
            except Exception as exc:  # noqa: BLE001 - per-snapshot resilience
                logger.error(
                    "snapshot_build_failed",
                    ticker=ticker,
                    as_of=str(as_of),
                    exc=str(exc),
                )
                continue
            db.add(
                BacktestSnapshotRow(
                    id=payload.id or uuid.uuid4(),
                    run_id=run_row.id,
                    ticker=payload.ticker,
                    as_of_date=payload.as_of_date,
                    decision_input=_json_safe(payload.decision_input),
                    data_quality={k: v.value for k, v in payload.data_quality.items()},
                    built_at=payload.built_at,
                )
            )
            await db.flush()

    run_row.finished_at = datetime.now(UTC)
    run_row.status = BacktestRunStatus.COMPLETED.value
    await db.commit()

    return BacktestRunMeta(
        id=run_row.id,
        started_at=run_row.started_at,
        finished_at=run_row.finished_at,
        date_from=run_row.date_from,
        date_to=run_row.date_to,
        cadence=BacktestCadence(run_row.cadence),
        universe=run_row.universe,
        weights_version=run_row.weights_version,
        engine_version=run_row.engine_version,
        status=BacktestRunStatus.COMPLETED,
        notes=run_row.notes,
    )
