"""Ticker-level routes — Layer 2 pillar drill-downs.

This is where the watchlist surfaces per-ticker scoring. First endpoint:
`GET /tickers/{ticker}/smart_money` returns the smart_money `PillarScore`
(SPEC §6) for any ticker on the active watchlist.

The pillar is computed on demand from the (currently stubbed) OpenInsider
source. Once SPEC §15 sprint 3 lands real Form 4 scraping, this route picks
up real scores automatically — no signature changes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from functools import partial
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from pydantic import BaseModel
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.ai.decision_advisor import generate_timing_plan, synthesize_full_decision
from src.api.dependencies import (
    get_fred_source,
    get_google_trends_source,
    get_openinsider_source,
    get_outcome_evaluator,
    get_sec_edgar_source,
    get_yfinance_source,
)
from src.config import settings
from src.db.models import Decision as DBDecision
from src.db.session import get_session
from src.decisions.schemas import DecisionDelta, DecisionSnapshotOut
from src.outcomes.evaluator import OutcomeEvaluator
from src.scoring.base import (
    ActionType,
    Decision,
    LayerScore,
    PillarScore,
    RiskOverride,
    TimingPlan,
)
from src.scoring.decision_engine import compute_decision
from src.scoring.layer2_selection import (
    INSIDER_LOOKBACK_DAYS,
    compute_layer2,
    compute_sentiment_contrarian,
    compute_valuation,
    score_earnings_momentum,
    score_smart_money,
)
from src.scoring.layer3_timing import compute_layer3
from src.sources.base import SourceError
from src.sources.fred import FredSource
from src.sources.google_trends import GoogleTrendsSource, TrendSeries
from src.sources.openinsider import OpenInsiderSource
from src.sources.sec_edgar import SecEdgarSource
from src.sources.yfinance_src import (
    EarningsHistory,
    EpsTrend,
    QuarterlyRevenue,
    ShortInterest,
    ValuationInfo,
    YFinanceSource,
)

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/tickers", tags=["tickers"])


def _validate_ticker(ticker: str) -> str:
    """Normalize + check membership in the active watchlist (SPEC §6 universe gate)."""
    normalized = ticker.upper()
    if normalized not in {t.upper() for t in settings.watchlist}:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"ticker {normalized!r} not in active watchlist; "
                f"valid: {sorted(settings.watchlist)}"
            ),
        )
    return normalized


@router.get(
    "/{ticker}/smart_money",
    response_model=PillarScore,
    summary="Layer 2 smart_money pillar for a single ticker",
)
async def get_ticker_smart_money(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    openinsider: Annotated[OpenInsiderSource, Depends(get_openinsider_source)],
) -> PillarScore:
    """Compute the smart_money pillar (weight 0.30 in Layer 2) for `ticker`.

    Pulls insider transactions from OpenInsider (currently stubbed → empty list,
    score=0) and scores the 4 SPEC §6 signals. Only `insider_cluster_buying`
    runs against real data right now; the other three signals (13F deltas,
    13D/13G filings, congressional buys) are scored as neutral placeholders
    until their respective sources land.
    """
    normalized = _validate_ticker(ticker)

    try:
        transactions = await openinsider.fetch_recent_transactions(
            normalized, lookback_days=INSIDER_LOOKBACK_DAYS
        )
    except SourceError as exc:
        logger.error("smart_money_source_error", ticker=normalized, error=str(exc)[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream insider source failed: {exc}",
        ) from exc

    pillar = score_smart_money(normalized, transactions, datetime.now(UTC))
    return pillar


@router.get(
    "/{ticker}/earnings_momentum",
    response_model=PillarScore,
    summary="Layer 2 earnings_momentum pillar for a single ticker",
)
async def get_ticker_earnings_momentum(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
) -> PillarScore:
    """Compute the earnings_momentum pillar (weight 0.30 in Layer 2).

    Pulls three pieces of data from yfinance:
    - `Ticker.eps_trend` → consensus-revision momentum (90d)
    - `Ticker.earnings_history` → last-quarter beat/miss magnitude
    - `Ticker.quarterly_financials` → YoY revenue growth

    ETFs (SPY, XLE) short-circuit inside `score_earnings_momentum` with
    `score=0, weight=0, metadata={"skipped": True, ...}` — no yfinance calls
    are saved for them, but the data we fetch is harmless on ETFs (empty
    DataFrames). The route still issues the requests for simplicity; the
    aggregator decides what to do with the zero-weighted pillar.
    """
    normalized = _validate_ticker(ticker)

    try:
        eps_trend: EpsTrend = await yfin.fetch_eps_trend(normalized)
        earnings_history: EarningsHistory = await yfin.fetch_earnings_history(normalized)
        quarterly_revenue: QuarterlyRevenue = await yfin.fetch_quarterly_revenue(normalized)
    except SourceError as exc:
        logger.error(
            "earnings_momentum_source_error",
            ticker=normalized,
            error=str(exc)[:200],
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream yfinance source failed: {exc}",
        ) from exc

    pillar = score_earnings_momentum(
        normalized,
        eps_trend,
        earnings_history,
        quarterly_revenue,
        datetime.now(UTC),
    )
    return pillar


@router.get(
    "/{ticker}/sentiment_contrarian",
    response_model=PillarScore,
    summary="Layer 2 sentiment_contrarian pillar for a single ticker",
)
async def get_ticker_sentiment_contrarian(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
    openinsider: Annotated[OpenInsiderSource, Depends(get_openinsider_source)],
    google_trends: Annotated[GoogleTrendsSource, Depends(get_google_trends_source)],
) -> PillarScore:
    """Compute the sentiment_contrarian pillar (SPEC §6, weight 0.15 in Layer 2).

    Three live signals + one stub:
    - `google_trends_extreme` — pytrends 52-week percentile (contrarian)
    - `short_interest_dynamics` — yfinance shortPercentOfFloat + insider context
    - `put_call_ratio` — yfinance nearest-expiry option volume ratio
    - `social_sentiment_zscore` — stub (weight 0.0, Reddit/X post-MVP)

    Network failures on individual signals degrade to score=0 with a
    metadata flag; the pillar never raises. Google Trends specifically
    is rate-limited aggressively; if the 3-retry budget exhausts, the
    pillar reports `google_trends_unavailable=True` in the signal metadata.
    """
    normalized = _validate_ticker(ticker)
    ts = datetime.now(UTC)

    if normalized in {t.upper() for t in settings.etf_list}:
        return compute_sentiment_contrarian(
            normalized,
            trend=None,
            short_interest=ShortInterest(ticker=normalized),
            put_call_ratio=None,
            insider_transactions=[],
            as_of=ts,
        )

    try:
        transactions = await openinsider.fetch_recent_transactions(
            normalized, lookback_days=INSIDER_LOOKBACK_DAYS
        )
        short_interest: ShortInterest = await yfin.fetch_short_interest(normalized)
        put_call_ratio = await yfin.fetch_nearest_put_call_ratio(normalized)
    except SourceError as exc:
        logger.error(
            "sentiment_contrarian_source_error",
            ticker=normalized,
            error=str(exc)[:200],
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream source failed: {exc}",
        ) from exc

    # Trends fetched separately — failure must NOT 502 the route; it's the
    # flakiest upstream and the pillar is built to degrade.
    trend: TrendSeries | None = None
    try:
        trend = await google_trends.fetch_interest_over_time(normalized)
    except SourceError as exc:
        logger.warning(
            "google_trends_route_degraded",
            ticker=normalized,
            error=str(exc)[:200],
        )

    return compute_sentiment_contrarian(
        normalized,
        trend=trend,
        short_interest=short_interest,
        put_call_ratio=put_call_ratio,
        insider_transactions=transactions,
        as_of=ts,
    )


@router.get(
    "/{ticker}/valuation",
    response_model=PillarScore,
    summary="Layer 2 valuation pillar for a single ticker",
)
async def get_ticker_valuation(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
    fred: Annotated[FredSource, Depends(get_fred_source)],
) -> PillarScore:
    """Compute the valuation pillar (SPEC §6, weight 0.10 in Layer 2).

    Three signals from yfinance + FRED:
    - `pe_vs_own_historical` — forwardPE / trailingPE (growth-pricing proxy)
    - `fcf_yield_vs_10y` — FCF/market_cap spread vs DGS10 10y treasury
    - `peg_ratio` — yfinance trailingPegRatio (PEG)

    Missing earnings / FCF / PEG (BRK.B-class names, financials,
    negative-earnings growth) cleanly degrade individual signals to
    score=0 with a `pe_not_meaningful` / `missing_data` metadata flag.
    """
    normalized = _validate_ticker(ticker)
    ts = datetime.now(UTC)

    if normalized in {t.upper() for t in settings.etf_list}:
        return compute_valuation(
            normalized,
            valuation_info=ValuationInfo(ticker=normalized),
            ten_year_yield_pct=None,
            as_of=ts,
        )

    try:
        valuation_info: ValuationInfo = await yfin.fetch_valuation_info(normalized)
        ten_year_yield_pct = await fred.fetch_dgs10_latest()
    except SourceError as exc:
        logger.error(
            "valuation_source_error",
            ticker=normalized,
            error=str(exc)[:200],
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream source failed: {exc}",
        ) from exc

    return compute_valuation(
        normalized,
        valuation_info=valuation_info,
        ten_year_yield_pct=ten_year_yield_pct,
        as_of=ts,
    )


@router.get(
    "/{ticker}/layer2",
    response_model=LayerScore,
    summary="Full Layer 2 (selection) score with all 5 pillars",
)
async def get_ticker_layer2(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
    openinsider: Annotated[OpenInsiderSource, Depends(get_openinsider_source)],
    fred: Annotated[FredSource, Depends(get_fred_source)],
    google_trends: Annotated[GoogleTrendsSource, Depends(get_google_trends_source)],
) -> LayerScore:
    """Compute the full Layer 2 `LayerScore` for `ticker`.

    Flow (SPEC §6):
      1. ETF bypass: SPY / XLE return `score=0, weight=0.50` + `etf_bypass`
         metadata. No fetching.
      2. Filters: any failed eliminating filter returns `score=-3.0` (the
         elimination sentinel) plus the list of reasons. No pillar work.
      3. Five pillars in parallel: smart_money + earnings_momentum (real),
         plus analyst_filtered + sentiment_contrarian + valuation (stubs).
      4. Weighted aggregate WITHOUT renormalization — stubs honestly mute
         the layer score.
    """
    normalized = _validate_ticker(ticker)
    try:
        return await compute_layer2(
            normalized,
            yfin=yfin,
            openinsider=openinsider,
            fred=fred,
            google_trends=google_trends,
        )
    except SourceError as exc:
        logger.error("layer2_source_error", ticker=normalized, error=str(exc)[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream source failed: {exc}",
        ) from exc


@router.get(
    "/{ticker}/layer3",
    response_model=LayerScore,
    summary="Full Layer 3 (timing) score with all 5 signals",
)
async def get_ticker_layer3(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
) -> LayerScore:
    """Compute the full Layer 3 `LayerScore` (SPEC §7).

    All 5 timing signals are surfaced in the `timing` pillar:
    `support_resistance_distance`, `rsi_weekly`, `realized_vol_regime`
    (real) plus `volume_profile`, `options_skew` (stubs). Unlike Layer 2,
    ETFs go through the same scoring path — pure technical signals apply.
    """
    normalized = _validate_ticker(ticker)
    try:
        return await compute_layer3(normalized, yfin=yfin)
    except SourceError as exc:
        logger.error("layer3_source_error", ticker=normalized, error=str(exc)[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream yfinance source failed: {exc}",
        ) from exc


class DecisionResponse(BaseModel):
    """Wire format for `GET /tickers/{ticker}/decision`.

    Mirrors `Decision` (Pydantic, SPEC §4) but adds an explicit `reasoning_md`
    that is only populated when `synthesis=true`. Returned as a flat dict so
    the frontend can pluck fields without descending into model trees.
    """

    ticker: str
    timestamp: str
    total_score: float
    action: str
    position_size_pct: float
    confidence: float
    layers: list[LayerScore]
    risk_overrides: list[RiskOverride]
    claude_overrides: list[str]
    metadata: dict[str, object]
    reasoning_md: str | None = None
    timing_plan: TimingPlan | None = None
    raw_signals: dict[str, object]
    delta: DecisionDelta

    @classmethod
    def from_decision(
        cls,
        decision: Decision,
        raw_signals: dict[str, object],
        include_reasoning: bool,
        delta: DecisionDelta,
    ) -> DecisionResponse:
        # Surface `decision.metadata` directly (carries eliminated_by_filters,
        # etf_bypass, etc) and add per-layer metadata alongside for callers
        # that want the breakdown without descending into the layer list.
        meta: dict[str, object] = {
            **decision.metadata,
            "layer_metadata": {layer.layer: layer.metadata for layer in decision.layers},
        }
        return cls(
            ticker=decision.ticker,
            timestamp=decision.timestamp.isoformat(),
            total_score=decision.total_score,
            action=decision.action.value,
            position_size_pct=decision.position_size_pct,
            confidence=decision.confidence,
            layers=decision.layers,
            risk_overrides=decision.risk_overrides,
            claude_overrides=decision.claude_overrides,
            metadata=meta,
            reasoning_md=decision.reasoning_md if include_reasoning else None,
            timing_plan=decision.timing_plan,
            raw_signals=raw_signals,
            delta=delta,
        )


@router.get(
    "/{ticker}/decision",
    response_model=DecisionResponse,
    summary="Full per-ticker decision (L1+L2+L3 → action + position + risk)",
)
async def get_ticker_decision(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    fred: Annotated[FredSource, Depends(get_fred_source)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
    openinsider: Annotated[OpenInsiderSource, Depends(get_openinsider_source)],
    google_trends: Annotated[GoogleTrendsSource, Depends(get_google_trends_source)],
    sec_edgar: Annotated[SecEdgarSource, Depends(get_sec_edgar_source)],
    db: Annotated[AsyncSession, Depends(get_session)],
    outcome_evaluator: Annotated[OutcomeEvaluator, Depends(get_outcome_evaluator)],
    synthesis: Annotated[
        bool, Query(description="Append Gemini-generated reasoning_md (slower).")
    ] = False,
    persist: Annotated[
        bool,
        Query(
            description=(
                "Persist the decision snapshot to the DB as ON_DEMAND. "
                "Default False so opening the dashboard does not pollute the "
                "table — only the scheduled job writes by default."
            ),
        ),
    ] = False,
) -> DecisionResponse:
    """End-to-end decision for `ticker` (SPEC §8).

    Runs the three scoring layers in parallel, blends with SPEC §8 weights,
    maps to (action, position_size), computes coverage-based confidence,
    applies the Risk Management overlay, and (optionally) persists.

    With `synthesis=true` the response also includes `reasoning_md`, a
    Spanish markdown narrative generated by Gemini against the
    deterministic decision. The synthesis layer is grounding-constrained
    (SPEC §9) — it never changes the action or position size.
    """
    normalized = _validate_ticker(ticker)

    # Timing plan generation (SPEC §9 Mode 2) is gated behind the same
    # `synthesis` flag as the reasoning narrative — both are slower AI steps,
    # so the default dashboard path stays LLM-free. The advisor is attached
    # inside `compute_decision` so the snapshot persists the plan too.
    timing_advisor = (
        partial(generate_timing_plan, watchlist={t.upper() for t in settings.watchlist})
        if synthesis
        else None
    )

    try:
        decision, raw_signals, delta = await compute_decision(
            normalized,
            fred=fred,
            yfin=yfin,
            openinsider=openinsider,
            google_trends=google_trends,
            sec_edgar=sec_edgar,
            db=db,
            persist=persist,
            timing_advisor=timing_advisor,
        )
    except SourceError as exc:
        logger.error("decision_source_error", ticker=normalized, error=str(exc)[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream source failed: {exc}",
        ) from exc

    if persist:
        await _seed_outcome_skeleton(outcome_evaluator, db, normalized, decision.timestamp)

    if synthesis:
        try:
            decision.reasoning_md = await synthesize_full_decision(decision, raw_signals)
        except Exception as exc:  # noqa: BLE001 — log + degrade, never propagate
            # Log full context (no swallow) and surface the failure on the
            # response via `metadata.synthesis_error`, keeping `reasoning_md=""`
            # so callers can branch cleanly on truthiness.
            logger.exception(
                "decision_synthesis_failed",
                ticker=normalized,
                error_type=type(exc).__name__,
                error=str(exc)[:500],
            )
            decision.reasoning_md = ""
            decision.metadata["synthesis_error"] = f"{type(exc).__name__}: {str(exc)[:500]}"

    return DecisionResponse.from_decision(
        decision, raw_signals, include_reasoning=synthesis, delta=delta
    )


async def _seed_outcome_skeleton(
    evaluator: OutcomeEvaluator,
    db: AsyncSession,
    ticker: str,
    decision_timestamp: datetime,
) -> None:
    """Best-effort: create the empty outcome row for the just-persisted decision.

    `compute_decision` lets the DB stamp `created_at` itself via `func.now()`,
    so we can't use the in-memory `decision.timestamp` as the FK directly.
    We re-query the latest snapshot for the ticker (just inserted, same
    transaction context) and use its actual `created_at`.

    Errors are logged but do not fail the user-facing request — outcome
    tracking is a background concern.
    """
    try:
        stmt = (
            select(DBDecision)
            .where(DBDecision.ticker == ticker)
            .order_by(desc(DBDecision.created_at))
            .limit(1)
        )
        row = (await db.execute(stmt)).scalar_one_or_none()
        if row is None:
            logger.warning("outcome_skeleton_skipped_no_row", ticker=ticker)
            return
        if row.entry_price is None:
            logger.info(
                "outcome_skeleton_skipped_no_entry_price",
                ticker=ticker,
                decision_id=row.id,
            )
            return
        await evaluator.ensure_outcome_exists(ticker, row.created_at, session=db)
    except Exception as exc:  # noqa: BLE001 — never fail the request over a side effect
        logger.warning(
            "outcome_skeleton_seed_failed",
            ticker=ticker,
            decision_ts=decision_timestamp.isoformat(),
            error_type=type(exc).__name__,
            error=str(exc)[:200],
        )


def _snapshot_from_row(row: DBDecision) -> DecisionSnapshotOut:
    """Project one DBDecision row into the public snapshot read model."""
    return DecisionSnapshotOut(
        id=row.id,
        ticker=row.ticker,
        created_at=row.created_at,
        total_score=float(row.total_score),
        layer1_score=float(row.layer1_score) if row.layer1_score is not None else None,
        layer2_score=float(row.layer2_score) if row.layer2_score is not None else None,
        layer3_score=float(row.layer3_score) if row.layer3_score is not None else None,
        pillar_scores={k: float(v) for k, v in (row.pillar_scores or {}).items()},
        action=ActionType(row.action.value),
        pre_overlay_action=(
            ActionType(row.pre_overlay_action.value) if row.pre_overlay_action is not None else None
        ),
        position_size_pct=float(row.position_size),
        confidence=float(row.confidence) if row.confidence is not None else None,
        pillars_active=row.pillars_active,
        entry_price=float(row.entry_price) if row.entry_price is not None else None,
        risk_overrides=row.risk_overrides or [],
        raw_signals=row.raw_signals or {},
        portfolio_snapshot=row.portfolio_snapshot or {},
        reasoning_md=row.reasoning_md,
        timing_plan=row.timing_plan_json,
        app_version=row.app_version,
    )


@router.get(
    "/{ticker}/decision/latest",
    response_model=DecisionSnapshotOut,
    summary="Latest persisted decision snapshot for a ticker",
)
async def get_ticker_decision_latest(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    db: Annotated[AsyncSession, Depends(get_session)],
) -> DecisionSnapshotOut:
    """Return the most recent decision snapshot in the DB. 404 if none."""
    normalized = _validate_ticker(ticker)
    stmt = (
        select(DBDecision)
        .where(DBDecision.ticker == normalized)
        .order_by(desc(DBDecision.created_at))
        .limit(1)
    )
    row = (await db.execute(stmt)).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"no decision history for {normalized!r}",
        )
    return _snapshot_from_row(row)


@router.get(
    "/{ticker}/decision/history",
    response_model=list[DecisionSnapshotOut],
    summary="Recent decision snapshots for a ticker (most recent first)",
)
async def get_ticker_decision_history(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    db: Annotated[AsyncSession, Depends(get_session)],
    limit: Annotated[
        int,
        Query(ge=1, le=200, description="Max rows to return. Capped at 200."),
    ] = 50,
) -> list[DecisionSnapshotOut]:
    """Return up to `limit` snapshots ordered most-recent first."""
    normalized = _validate_ticker(ticker)
    stmt = (
        select(DBDecision)
        .where(DBDecision.ticker == normalized)
        .order_by(desc(DBDecision.created_at))
        .limit(limit)
    )
    rows = (await db.execute(stmt)).scalars().all()
    return [_snapshot_from_row(row) for row in rows]


__all__ = ["router"]
