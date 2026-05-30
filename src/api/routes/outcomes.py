"""Outcome tracking endpoints.

Three handlers, all backed by the file-based `OutcomeStore`:

- `GET /tickers/{ticker}/outcomes`  → per-ticker history, newest first.
- `GET /outcomes/summary`           → aggregate hit-rate / alpha by action
                                       (and optionally by window).
- `POST /outcomes/evaluate`         → admin trigger for the daily cycle.

Aggregations are computed in Python (small N) rather than pushed to a DB —
the whole point of the file-based phase is to avoid premature schema work.
"""

from __future__ import annotations

import statistics
from datetime import date
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from pydantic import BaseModel, Field

from src.api.dependencies import get_outcome_evaluator, get_outcome_store
from src.config import settings
from src.db.models import ActionType
from src.outcomes.evaluator import OutcomeEvaluator
from src.outcomes.models import DecisionOutcome, OutcomeWindow
from src.outcomes.store import OutcomeStore

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["outcomes"])


def _validate_ticker(ticker: str) -> str:
    """Mirror the gate in `tickers.py` so /outcomes endpoints stay scoped to the watchlist."""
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


# ===== Response shapes =====


class OutcomeBucketSummary(BaseModel):
    """Per-action aggregate for a given window (or all windows together)."""

    action: ActionType | None = None
    window: OutcomeWindow | None = None
    n_decisions: int
    n_hits: int
    hit_rate: float | None = None
    mean_alpha: float | None = None
    median_alpha: float | None = None
    mean_return: float | None = None
    stddev_alpha: float | None = None


class SummaryResponse(BaseModel):
    """Either a single bucket (when `action` filter was provided) or one per action."""

    filter_action: ActionType | None
    filter_window: OutcomeWindow | None
    since: date | None
    buckets: list[OutcomeBucketSummary] = Field(default_factory=list)


class EvaluationReportResponse(BaseModel):
    evaluated_count: int
    pending_count: int
    abandoned_count: int
    errors: list[dict[str, str]]


# ===== Endpoints =====


@router.get(
    "/tickers/{ticker}/outcomes",
    response_model=list[DecisionOutcome],
    summary="Decision outcomes for a ticker (newest first)",
)
async def get_ticker_outcomes(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    store: Annotated[OutcomeStore, Depends(get_outcome_store)],
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    include_pending: Annotated[
        bool,
        Query(
            description=(
                "Include outcomes whose 3 windows aren't all resolved yet. "
                "Default True so the dashboard can show in-flight tracking."
            ),
        ),
    ] = True,
) -> list[DecisionOutcome]:
    normalized = _validate_ticker(ticker)
    rows = await store.list_for_ticker(normalized)
    if not include_pending:
        rows = [r for r in rows if r.is_complete]
    rows.sort(key=lambda r: r.decision_timestamp, reverse=True)
    return rows[:limit]


@router.get(
    "/outcomes/summary",
    response_model=SummaryResponse,
    summary="Aggregate hit rate + alpha by action (and optionally window)",
)
async def get_outcomes_summary(
    store: Annotated[OutcomeStore, Depends(get_outcome_store)],
    action: Annotated[
        ActionType | None,
        Query(description="Filter to one action. Omit to bucket the response by action."),
    ] = None,
    window: Annotated[
        OutcomeWindow | None,
        Query(description="Filter to one window. Omit to aggregate across all windows."),
    ] = None,
    since: Annotated[
        date | None,
        Query(description="Only include outcomes whose decision_timestamp is on/after this date."),
    ] = None,
) -> SummaryResponse:
    rows = await _load_all_outcomes(store)
    rows = _filter_outcomes(rows, since=since, action=action)
    metrics = _flatten_metrics(rows, window=window, action_filter=action)

    if action is not None:
        bucket = _bucket(metrics, action=action, window=window)
        buckets = [bucket]
    else:
        buckets = []
        for grouping_action in sorted({m.action for m in metrics}, key=lambda a: a.value):
            subset = [m for m in metrics if m.action == grouping_action]
            buckets.append(_bucket(subset, action=grouping_action, window=window))

    return SummaryResponse(
        filter_action=action,
        filter_window=window,
        since=since,
        buckets=buckets,
    )


@router.post(
    "/outcomes/evaluate",
    response_model=EvaluationReportResponse,
    summary="Run the daily outcome evaluation cycle on demand (admin).",
)
async def post_run_evaluation(
    evaluator: Annotated[OutcomeEvaluator, Depends(get_outcome_evaluator)],
) -> EvaluationReportResponse:
    report = await evaluator.run_evaluation_cycle()
    return EvaluationReportResponse(
        evaluated_count=report.evaluated_count,
        pending_count=report.pending_count,
        abandoned_count=report.abandoned_count,
        errors=[
            {
                "ticker": ticker,
                "decision_timestamp": ts.isoformat(),
                "error": err,
            }
            for ticker, ts, err in report.errors
        ],
    )


# ===== Aggregation helpers =====


class _FlatMetric(BaseModel):
    """Internal — one (action, window) measurement that contributes to a bucket."""

    action: ActionType
    window: OutcomeWindow
    alpha_pct: float | None
    return_pct: float | None
    hit: bool | None


async def _load_all_outcomes(store: OutcomeStore) -> list[DecisionOutcome]:
    tickers = await store.list_all_tickers()
    out: list[DecisionOutcome] = []
    for ticker in tickers:
        out.extend(await store.list_for_ticker(ticker))
    return out


def _filter_outcomes(
    rows: list[DecisionOutcome],
    *,
    since: date | None,
    action: ActionType | None,
) -> list[DecisionOutcome]:
    def _keep(row: DecisionOutcome) -> bool:
        if action is not None and row.action_at_decision != action:
            return False
        return not (since is not None and row.decision_timestamp.date() < since)

    return [r for r in rows if _keep(r)]


def _flatten_metrics(
    rows: list[DecisionOutcome],
    *,
    window: OutcomeWindow | None,
    action_filter: ActionType | None,
) -> list[_FlatMetric]:
    out: list[_FlatMetric] = []
    for row in rows:
        for win, metric in row.windows.items():
            if window is not None and win != window:
                continue
            if metric.evaluated_at is None:
                continue  # still pending — exclude from aggregation
            if action_filter is not None and row.action_at_decision != action_filter:
                continue
            out.append(
                _FlatMetric(
                    action=row.action_at_decision,
                    window=win,
                    alpha_pct=metric.alpha_pct,
                    return_pct=metric.return_pct,
                    hit=metric.hit,
                )
            )
    return out


def _bucket(
    metrics: list[_FlatMetric],
    *,
    action: ActionType | None,
    window: OutcomeWindow | None,
) -> OutcomeBucketSummary:
    n = len(metrics)
    if n == 0:
        return OutcomeBucketSummary(
            action=action, window=window, n_decisions=0, n_hits=0, hit_rate=None
        )
    hits = [m for m in metrics if m.hit is True]
    measurable = [m for m in metrics if m.hit is not None]
    alphas = [m.alpha_pct for m in metrics if m.alpha_pct is not None]
    returns = [m.return_pct for m in metrics if m.return_pct is not None]
    hit_rate = (len(hits) / len(measurable)) if measurable else None
    return OutcomeBucketSummary(
        action=action,
        window=window,
        n_decisions=n,
        n_hits=len(hits),
        hit_rate=hit_rate,
        mean_alpha=statistics.fmean(alphas) if alphas else None,
        median_alpha=statistics.median(alphas) if alphas else None,
        mean_return=statistics.fmean(returns) if returns else None,
        stddev_alpha=statistics.pstdev(alphas) if len(alphas) >= 2 else None,
    )


__all__ = ["router"]
