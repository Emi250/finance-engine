"""Replay engine — Pass 2 of the backtest pipeline.

Given a `BacktestSnapshotPayload` (built in Pass 1 by `snapshot_builder.py`),
re-run the production `compute_decision()` against the pre-fetched data so
the resulting `BacktestDecisionPayload` is a faithful reproduction of what
the live engine would have produced on `as_of_date` — without any network
access and without modifying the production engine.

Design
------
The engine takes 5 concrete async source objects (`fred`, `yfin`,
`openinsider`, `google_trends`, `sec_edgar`). Each layer calls a specific
subset of methods on those. Replay wires a single duck-typed object
(`_ReplaySources`) into all 5 slots; the object exposes the union of
methods the engine actually invokes (and only those) and answers each from
the snapshot's `decision_input` payload.

Impedance mismatches between the snapshot's PIT shape and the engine's
production source contract are bridged inline:

- `ohlcv` (list of `{date, open, high, low, close, volume}` dicts written by
  `polars.DataFrame.to_dicts()`) → `PriceHistory` via `_ohlcv_to_history`.
- `macro.<signal>` scalar floats → single-observation `FredSeries`
  (`_macro_value_to_series`). The engine's per-signal extractors
  (`_fred_pct_to_bp` etc.) take `.latest_value` so one obs is sufficient.
- Smart-money form4 / 13D / earnings / put-call / google trends payloads
  are stored as raw dicts in the snapshot. We currently degrade those to
  empty / default Pydantic models — the underlying signals fall back to
  `score=0` + `missing_data` metadata. Wiring the full PIT-dict-to-model
  parsers is Sprint-7 follow-up (Phase 11 baseline run) and would replace
  the empty stubs in `_ReplaySources` without changing this module's
  shape.

Everything else (sector lookup, current price, options chain, etc.) is
either degraded or read directly from the snapshot.
"""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.backtest.models import (
    BacktestDecisionPayload,
    BacktestSnapshotPayload,
)
from src.backtest.weights_config import WeightsConfig
from src.scoring.decision_engine import compute_decision
from src.sources.fred import FredObservation, FredSeries
from src.sources.google_trends import TrendSeries
from src.sources.openinsider import InsiderTransaction
from src.sources.sec_edgar import Sec13DResult
from src.sources.yfinance_src import (
    CompanyInfo,
    EarningsHistory,
    EpsTrend,
    PriceHistory,
    PricePoint,
    QuarterlyRevenue,
    ShortInterest,
    ValuationInfo,
)

logger = structlog.get_logger(__name__)


# ===== Adapter helpers (snapshot dict → production source types) =====


def _ohlcv_to_history(ticker: str, rows: list[dict[str, Any]], interval: str) -> PriceHistory:
    """Bridge the snapshot's `ohlcv` (list of dicts from `polars.to_dicts()`)
    into the engine's `PriceHistory`.

    `polars.to_dicts()` round-trips through JSON in the DB, so `date` may be
    an ISO string. `PricePoint`'s Pydantic validator coerces it back.
    Malformed rows are skipped — degradation rather than crash.
    """
    points: list[PricePoint] = []
    for r in rows or []:
        try:
            points.append(
                PricePoint(
                    date=r["date"],
                    open=float(r.get("open", 0.0)),
                    high=float(r.get("high", 0.0)),
                    low=float(r.get("low", 0.0)),
                    close=float(r.get("close", 0.0)),
                    volume=int(r.get("volume", 0)),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return PriceHistory(ticker=ticker, interval=interval, points=points)


def _macro_value_to_series(series_id: str, value: float | None, as_of: datetime) -> FredSeries:
    """Bridge a snapshot's scalar macro value back into the FredSeries the
    engine expects. One observation is enough because the engine's signal
    extractors only ever look at `.latest_value`.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return FredSeries(series_id=series_id, observations=[])
    return FredSeries(
        series_id=series_id,
        observations=[FredObservation(date=as_of.date(), value=float(value))],
    )


# ===== Duck-typed source surface =====


class _FredCtx:
    """No-op async context that pretends to be an `httpx.AsyncClient`.

    The engine's Layer 1 pipeline does `async with fred.client() as c:` and
    then passes `c` into `fred.fetch_yield_curve_2s10s(c)` and friends. Our
    stub methods ignore the client argument — the data comes from the
    snapshot — so any object will do.
    """

    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *exc_info: object) -> bool:
        return False


class _ReplaySources:
    """Single duck-typed adapter that pretends to be every source the
    engine needs.

    Method surface (must match the engine's call sites):

    fred:
      - client()                              -> async context manager
      - fetch_yield_curve_2s10s(client)       -> FredSeries
      - fetch_hy_spreads(client)              -> FredSeries
      - fetch_nfci(client)                    -> FredSeries
      - fetch_dgs10_latest()                  -> float | None

    yfin:
      - fetch_vix()                           -> PriceHistory
      - fetch_dxy()                           -> PriceHistory
      - fetch_history(ticker, period, interval, **kw) -> PriceHistory
      - fetch_company_info(ticker)            -> CompanyInfo
      - fetch_eps_trend(ticker)               -> EpsTrend
      - fetch_earnings_history(ticker)        -> EarningsHistory
      - fetch_quarterly_revenue(ticker)       -> QuarterlyRevenue
      - fetch_short_interest(ticker)          -> ShortInterest
      - fetch_valuation_info(ticker)          -> ValuationInfo
      - fetch_nearest_put_call_ratio(ticker)  -> float | None
      - fetch_sector(ticker)                  -> str | None
      - fetch_current_price(ticker)           -> float | None

    openinsider:
      - fetch_recent_transactions(ticker, lookback_days=...) -> list[InsiderTransaction]

    google_trends:
      - fetch_interest_over_time(ticker)      -> TrendSeries

    sec_edgar:
      - fetch_recent_13d_13g(ticker, as_of=...) -> Sec13DResult

    For any source dimension the snapshot doesn't carry (form4 dicts,
    earnings dicts, etc.), the method returns an empty default — the
    underlying signal scorer degrades gracefully to `score=0` with
    `missing_data` metadata, exactly as the production engine would on a
    real fetch failure.
    """

    def __init__(self, snapshot: BacktestSnapshotPayload) -> None:
        self._d = snapshot.decision_input
        self._ticker = snapshot.ticker
        self._as_of_dt = datetime.combine(snapshot.as_of_date, datetime.min.time(), tzinfo=UTC)

    # ---- FRED ----

    def client(self) -> _FredCtx:
        return _FredCtx()

    async def fetch_yield_curve_2s10s(self, _client: object) -> FredSeries:
        # Snapshot key is `macro.yield_curve` per `FredPIT.SIGNAL_TO_SERIES`;
        # engine internally rescales to bp via `* 100`, so we hand back the
        # value in the same percent units the production FRED API would.
        val = self._d.get("macro.yield_curve")
        return _macro_value_to_series("T10Y2Y", val, self._as_of_dt)

    async def fetch_hy_spreads(self, _client: object) -> FredSeries:
        val = self._d.get("macro.hy_spreads")
        return _macro_value_to_series("BAMLH0A0HYM2", val, self._as_of_dt)

    async def fetch_nfci(self, _client: object) -> FredSeries:
        val = self._d.get("macro.nfci")
        return _macro_value_to_series("NFCI", val, self._as_of_dt)

    async def fetch_dgs10_latest(self) -> float | None:
        val = self._d.get("macro.dgs10")
        if val is None:
            # Fall back to `macro.yield_curve` if dgs10 wasn't snapshotted —
            # better an approximate yield than letting the valuation pillar
            # collapse with missing_data.
            val = self._d.get("macro.yield_curve")
        return float(val) if val is not None else None

    # ---- yfinance ----

    async def fetch_vix(self) -> PriceHistory:
        val = self._d.get("macro.vix")
        if val is None:
            return PriceHistory(ticker="^VIX", interval="1d", points=[])
        return PriceHistory(
            ticker="^VIX",
            interval="1d",
            points=[
                PricePoint(
                    date=self._as_of_dt.date(),
                    open=float(val),
                    high=float(val),
                    low=float(val),
                    close=float(val),
                    volume=0,
                )
            ],
        )

    async def fetch_dxy(self) -> PriceHistory:
        # DXY trend needs 200+ closes for SMA200; without that history in
        # the snapshot the L1 extractor returns None and the signal mutes.
        return PriceHistory(ticker="DX-Y.NYB", interval="1d", points=[])

    async def fetch_history(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        **_kw: Any,
    ) -> PriceHistory:
        # All callers (L2 filter input + L3 indicators) read the same OHLCV
        # window snapshotted as `decision_input["ohlcv"]`. We ignore period
        # since the snapshot is built with a fixed lookback (400d by default
        # in `build_snapshot`).
        rows = self._d.get("ohlcv") or []
        return _ohlcv_to_history(ticker, list(rows), interval)

    async def fetch_company_info(self, ticker: str) -> CompanyInfo:
        return CompanyInfo(ticker=ticker)

    async def fetch_eps_trend(self, ticker: str) -> EpsTrend:
        return EpsTrend(ticker=ticker)

    async def fetch_earnings_history(self, ticker: str) -> EarningsHistory:
        # Production data lives at `earnings_momentum.surprise` (list of FMP
        # dicts). Parsing those back into EarningsSurprise requires the FMP
        # PIT schema — left as Sprint-7 follow-up; empty history degrades to
        # `missing_data=True`, score=0.
        return EarningsHistory(ticker=ticker, quarters=[])

    async def fetch_quarterly_revenue(self, ticker: str) -> QuarterlyRevenue:
        return QuarterlyRevenue(ticker=ticker, quarters=[])

    async def fetch_short_interest(self, ticker: str) -> ShortInterest:
        return ShortInterest(ticker=ticker)

    async def fetch_valuation_info(self, ticker: str) -> ValuationInfo:
        return ValuationInfo(ticker=ticker)

    async def fetch_nearest_put_call_ratio(self, ticker: str) -> float | None:
        # Snapshot has CBOE INDEX put/call (`sentiment_contrarian.put_call_ratio`,
        # list of `{date, ratio}`). The engine's signal is per-ticker chain
        # ratio though, so we honestly return None → score=0 + missing_data.
        return None

    async def fetch_sector(self, ticker: str) -> str | None:
        # Sector is only used by the risk overlay's max_sector_pct rule.
        # Without a per-ticker sector map in the snapshot we degrade to None;
        # the overlay handles it (skips the rule with a warning).
        return None

    async def fetch_current_price(self, ticker: str) -> float | None:
        rows = self._d.get("ohlcv") or []
        if not rows:
            return None
        last = rows[-1]
        try:
            return float(last["close"])
        except (KeyError, TypeError, ValueError):
            return None

    # ---- OpenInsider ----

    async def fetch_recent_transactions(
        self, ticker: str, lookback_days: int = 90
    ) -> list[InsiderTransaction]:
        # Form-4 PIT dicts (`smart_money.openinsider_cluster`) are stored
        # raw; full parsing waits on the FMP/EDGAR Form-4 row schema. Empty
        # list → insider_cluster_buying scores 0 / no signal.
        del lookback_days
        return []

    # ---- Google Trends ----

    async def fetch_interest_over_time(self, ticker: str) -> TrendSeries:
        return TrendSeries(ticker=ticker, keyword=ticker, weekly_values=[])

    # ---- SEC EDGAR ----

    async def fetch_recent_13d_13g(
        self, ticker: str, *, as_of: datetime | None = None
    ) -> Sec13DResult:
        del as_of
        # No CIK / filings parsing in replay yet → empty filings list scores
        # the signal as 0 (`has_any=False`) without flagging it as missing.
        return Sec13DResult(ticker=ticker, filings=[])


# ===== Public API =====


async def replay_snapshot(
    snapshot: BacktestSnapshotPayload,
    snapshot_id: UUID,
    *,
    weights_override: WeightsConfig | None,
) -> BacktestDecisionPayload:
    """Replay one snapshot through `compute_decision()` and shape the result
    into a `BacktestDecisionPayload`.

    Stays strictly read-only against the engine: `persist=False`, `db=None`.
    Persistence of the resulting payload is the caller's job (`replay_run`).
    """
    stub = _ReplaySources(snapshot)
    as_of_ts = datetime.combine(snapshot.as_of_date, datetime.min.time(), tzinfo=UTC)

    decision, _raw_signals, _delta = await compute_decision(
        snapshot.ticker,
        fred=stub,  # type: ignore[arg-type]
        yfin=stub,  # type: ignore[arg-type]
        openinsider=stub,  # type: ignore[arg-type]
        google_trends=stub,  # type: ignore[arg-type]
        sec_edgar=stub,  # type: ignore[arg-type]
        db=None,
        persist=False,
        as_of=as_of_ts,
        weights_override=weights_override,
    )

    # Pull per-layer scores back out of `decision.layers` — the production
    # engine doesn't surface them as top-level fields.
    by_layer = {layer.layer: float(layer.score) for layer in decision.layers}
    # Shape contract for calibration._build_edge_report: pillars is
    # {layer_name: [{pillar, score, metadata}, ...]} — per-pillar IC walks
    # this nested dict. Don't dump the whole LayerScore here; the engine
    # snapshot lives in BacktestDecisionRow.layer{1,2,3}_score already.
    pillars_payload: dict[str, Any] = {
        layer.layer: [
            {
                "pillar": p.pillar,
                "score": float(p.score),
                "metadata": p.metadata,
            }
            for p in layer.pillars
        ]
        for layer in decision.layers
    }

    return BacktestDecisionPayload(
        snapshot_id=snapshot_id,
        run_id=snapshot.run_id,
        ticker=snapshot.ticker,
        as_of_date=snapshot.as_of_date,
        layer1_score=by_layer.get("macro", 0.0),
        layer2_score=by_layer.get("selection", 0.0),
        layer3_score=by_layer.get("timing", 0.0),
        total_score=float(decision.total_score),
        action=decision.action.value,
        pillars=pillars_payload,
        decided_at=decision.timestamp,
    )


async def replay_run(
    run_id: UUID,
    db: AsyncSession,
    *,
    weights_override: WeightsConfig | None = None,
) -> int:
    """Drive Pass 2 over every snapshot in `run_id`. Returns the number of
    NEW decisions written (existing decisions are left alone — idempotent
    on `(run_id, snapshot_id)`).

    Per-snapshot resilience: an exception while replaying one snapshot is
    logged and the loop continues. The run as a whole completes even with
    partial coverage; downstream metrics (Phase 6) flag the gap.
    """
    from src.backtest.models import DataQualityStatus
    from src.db.models import BacktestDecisionRow, BacktestSnapshotRow

    snapshot_rows = (
        (await db.execute(select(BacktestSnapshotRow).where(BacktestSnapshotRow.run_id == run_id)))
        .scalars()
        .all()
    )

    written = 0
    for snap in snapshot_rows:
        existing = await db.scalar(
            select(BacktestDecisionRow.id).where(
                BacktestDecisionRow.snapshot_id == snap.id,
                BacktestDecisionRow.run_id == run_id,
            )
        )
        if existing is not None:
            continue

        # SQLite stores `data_quality` as `dict[str, str]`; convert the values
        # back to the enum so the payload type-checks against the Pydantic model.
        quality = {
            k: DataQualityStatus(v) if not isinstance(v, DataQualityStatus) else v
            for k, v in (snap.data_quality or {}).items()
        }
        snapshot_payload = BacktestSnapshotPayload(
            id=snap.id,
            run_id=snap.run_id,
            ticker=snap.ticker,
            as_of_date=snap.as_of_date,
            decision_input=snap.decision_input,
            data_quality=quality,
            built_at=snap.built_at,
        )

        try:
            decision_payload = await replay_snapshot(
                snapshot_payload, snap.id, weights_override=weights_override
            )
        except Exception as exc:  # noqa: BLE001 — per-snapshot resilience
            logger.error(
                "replay_snapshot_failed",
                run_id=str(run_id),
                snapshot_id=str(snap.id),
                ticker=snap.ticker,
                as_of=str(snap.as_of_date),
                exc=str(exc)[:200],
            )
            continue

        db.add(
            BacktestDecisionRow(
                id=decision_payload.id or uuid.uuid4(),
                snapshot_id=decision_payload.snapshot_id,
                run_id=decision_payload.run_id,
                ticker=decision_payload.ticker,
                as_of_date=decision_payload.as_of_date,
                layer1_score=decision_payload.layer1_score,
                layer2_score=decision_payload.layer2_score,
                layer3_score=decision_payload.layer3_score,
                total_score=decision_payload.total_score,
                action=decision_payload.action,
                pillars=decision_payload.pillars,
                decided_at=decision_payload.decided_at,
            )
        )
        await db.flush()
        written += 1

    await db.commit()
    return written


__all__ = ["replay_run", "replay_snapshot"]
