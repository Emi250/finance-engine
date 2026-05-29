"""Outcome evaluator — turns persisted decisions into post-hoc accuracy data.

Two entry points:

- `ensure_outcome_exists(ticker, decision_timestamp)` is called from the
  `/decision?persist=true` route right after a new snapshot lands in the
  DB. It seeds an empty outcome skeleton (3 unfilled windows) so the daily
  job knows there's something to evaluate later. Idempotent.

- `run_evaluation_cycle(now)` is the daily job. It scans the store for
  matured-but-unevaluated windows, fetches the ticker + SPY close on
  each target date, computes return/alpha/hit, and upserts.

Pending vs. abandoned: a price miss within 5 days of the target date is
"pending" (try again tomorrow). After 5 days the metric is sealed with
`evaluated_at=now`, `price_at_target=None`, and the parent outcome rolls
to `final_state="abandoned"` once every window is resolved.

Decisions live in the DB (`DBDecision`), not on disk — the file-based
half is just the outcomes layer. The evaluator reads via SQLAlchemy and
writes via `OutcomeStore`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.db.models import ActionType
from src.db.models import Decision as DBDecision
from src.outcomes.models import (
    DecisionOutcome,
    OutcomeMetric,
    OutcomeWindow,
    hit_threshold_for_action,
)
from src.outcomes.store import OutcomeStore
from src.sources.base import SourceError
from src.sources.yfinance_src import YFinanceSource

logger = structlog.get_logger(__name__)

# How long after a window matures we keep retrying before declaring the ticker
# permanently unavailable (delisted, ticker rename, etc.).
ABANDON_AFTER_DAYS = 5


@dataclass
class EvaluationReport:
    """Summary returned by `run_evaluation_cycle` — visible via /outcomes/evaluate."""

    evaluated_count: int = 0
    pending_count: int = 0
    abandoned_count: int = 0
    errors: list[tuple[str, datetime, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "evaluated_count": self.evaluated_count,
            "pending_count": self.pending_count,
            "abandoned_count": self.abandoned_count,
            "errors": [
                {"ticker": t, "decision_timestamp": ts.isoformat(), "error": err}
                for t, ts, err in self.errors
            ],
        }


class OutcomeEvaluator:
    """Coordinator between `DBDecision` snapshots, yfinance, and the outcome store."""

    def __init__(
        self,
        outcome_store: OutcomeStore,
        yfinance_source: YFinanceSource,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        spy_ticker: str = "SPY",
    ) -> None:
        self._store = outcome_store
        self._yf = yfinance_source
        self._session_factory = session_factory
        self._spy_ticker = spy_ticker

    # ===== Skeleton creation =====

    async def ensure_outcome_exists(
        self,
        ticker: str,
        decision_timestamp: datetime,
        *,
        session: AsyncSession | None = None,
    ) -> DecisionOutcome:
        """Idempotently create the outcome skeleton for a persisted decision.

        Reads the matching `DBDecision` row (FK = `(ticker, created_at)`),
        builds a 3-window skeleton, and upserts. If the row is already
        present in the store, returns it unchanged.

        `session` is optional — when called from the request that just
        committed the snapshot we already have one; the scheduler-driven
        path opens its own.
        """
        normalized = ticker.upper()
        existing = await self._store.get(normalized, decision_timestamp)
        if existing is not None:
            return existing

        if session is None:
            async with self._session_factory() as fresh:
                row = await self._load_decision_row(fresh, normalized, decision_timestamp)
        else:
            row = await self._load_decision_row(session, normalized, decision_timestamp)

        if row is None:
            raise LookupError(
                f"no DBDecision row for ticker={normalized!r} "
                f"created_at={decision_timestamp.isoformat()}"
            )
        if row.entry_price is None:
            # Without an entry price there's nothing to compute a return against.
            raise ValueError(
                f"DBDecision row id={row.id} has entry_price=None — cannot track outcomes"
            )

        outcome = self._build_skeleton(row)
        await self._store.upsert(outcome)
        logger.info(
            "outcome_skeleton_created",
            ticker=normalized,
            decision_ts=decision_timestamp.isoformat(),
            entry_price=str(outcome.entry_price),
            action=outcome.action_at_decision.value,
        )
        return outcome

    @staticmethod
    async def _load_decision_row(
        session: AsyncSession, ticker: str, decision_timestamp: datetime
    ) -> DBDecision | None:
        stmt = (
            select(DBDecision)
            .where(DBDecision.ticker == ticker)
            .where(DBDecision.created_at == decision_timestamp)
            .limit(1)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    @staticmethod
    def _normalize_ts(ts: datetime) -> datetime:
        """Force timezone-aware UTC.

        SQLite drops `tzinfo` on DateTime columns, so a row read back from the
        test DB returns a naive datetime even though Postgres would preserve
        the offset. We anchor everything to UTC so outcome keys stay
        comparable across backends.
        """
        return ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)

    @classmethod
    def _build_skeleton(cls, row: DBDecision) -> DecisionOutcome:
        assert row.entry_price is not None
        action = ActionType(row.action.value)
        pre_overlay = ActionType(row.pre_overlay_action.value) if row.pre_overlay_action else action
        threshold, _comparator = hit_threshold_for_action(action)
        created_at = cls._normalize_ts(row.created_at)
        base_date = created_at.date()
        windows: dict[OutcomeWindow, OutcomeMetric] = {}
        for window in OutcomeWindow:
            windows[window] = OutcomeMetric(
                window=window,
                target_date=base_date + timedelta(days=window.days),
                hit_threshold_used=threshold,
            )
        pillar_scores = {k: float(v) for k, v in (row.pillar_scores or {}).items()}
        return DecisionOutcome(
            ticker=row.ticker,
            decision_timestamp=created_at,
            entry_price=Decimal(str(row.entry_price)),
            action_at_decision=action,
            pre_overlay_action=pre_overlay,
            pillar_scores_snapshot=pillar_scores,
            windows=windows,
            is_complete=False,
            final_state="pending",
        )

    # ===== Per-window evaluation =====

    async def evaluate_window(
        self,
        ticker: str,
        decision_timestamp: datetime,
        window: OutcomeWindow,
        *,
        now: datetime | None = None,
    ) -> OutcomeMetric:
        """Fetch ticker + SPY closes on `metric.target_date`, fill the metric.

        Returns the (possibly still-pending) updated metric — caller is
        expected to upsert the parent outcome. Pure: no DB writes here.
        """
        now = now or datetime.now(UTC)
        outcome = await self._store.get(ticker, decision_timestamp)
        if outcome is None:
            raise LookupError(
                f"no outcome for ticker={ticker!r} ts={decision_timestamp.isoformat()}"
            )
        metric = outcome.windows[window]

        ticker_result = await self._yf.fetch_price_at_date(ticker, metric.target_date)
        spy_result = await self._yf.fetch_price_at_date(self._spy_ticker, metric.target_date)

        days_overdue = (now.date() - metric.target_date).days
        give_up = days_overdue > ABANDON_AFTER_DAYS

        if ticker_result is None or spy_result is None:
            if not give_up:
                # Still in retry window — leave metric untouched (pending).
                return metric
            # Seal as abandoned: evaluated_at set, price stays None.
            return metric.model_copy(
                update={
                    "evaluated_at": now,
                    "actual_trading_date": None,
                    "price_at_target": None,
                    "return_pct": None,
                    "spy_return_pct": None,
                    "alpha_pct": None,
                    "hit": None,
                }
            )

        ticker_close, ticker_actual_date = ticker_result
        spy_close, _ = spy_result

        return_pct = self._pct_change(outcome.entry_price, ticker_close)
        spy_return_pct = await self._spy_return_since(decision_timestamp, spy_close)

        alpha_pct = return_pct - spy_return_pct if spy_return_pct is not None else None
        hit = self._compute_hit(outcome.action_at_decision, alpha_pct, metric.hit_threshold_used)

        return metric.model_copy(
            update={
                "evaluated_at": now,
                "actual_trading_date": ticker_actual_date,
                "price_at_target": ticker_close,
                "return_pct": return_pct,
                "spy_return_pct": spy_return_pct,
                "alpha_pct": alpha_pct,
                "hit": hit,
            }
        )

    async def _spy_return_since(
        self, decision_timestamp: datetime, spy_close_at_target: Decimal
    ) -> float | None:
        """SPY % change from `decision_timestamp.date()` to the target close.

        Anchored on the SPY close on (or just before) the decision date — same
        backoff logic as the ticker side, so weekends/holidays don't break it.
        """
        spy_entry = await self._yf.fetch_price_at_date(self._spy_ticker, decision_timestamp.date())
        if spy_entry is None:
            return None
        spy_entry_close, _ = spy_entry
        return self._pct_change(spy_entry_close, spy_close_at_target)

    @staticmethod
    def _pct_change(start: Decimal, end: Decimal) -> float:
        if start <= 0:
            return 0.0
        return float((end - start) / start)

    @staticmethod
    def _compute_hit(action: ActionType, alpha_pct: float | None, threshold: float) -> bool | None:
        _, comparator = hit_threshold_for_action(action)
        if comparator == "skip" or alpha_pct is None:
            return None
        if comparator == "gt":
            return alpha_pct > threshold
        return alpha_pct < threshold

    # ===== Daily cycle =====

    async def run_evaluation_cycle(self, now: datetime | None = None) -> EvaluationReport:
        """Evaluate every matured window once; persist results."""
        now = now or datetime.now(UTC)
        report = EvaluationReport()
        pending_targets = await self._store.list_incomplete(now)

        # Group by (ticker, decision_timestamp) to upsert once per parent outcome.
        grouped: dict[tuple[str, datetime], list[OutcomeWindow]] = {}
        for ticker, ts, window in pending_targets:
            grouped.setdefault((ticker, ts), []).append(window)

        for (ticker, ts), windows in grouped.items():
            try:
                await self._evaluate_one(ticker, ts, windows, now, report)
            except Exception as exc:  # noqa: BLE001 — record + continue
                logger.exception(
                    "outcome_evaluation_failed",
                    ticker=ticker,
                    decision_ts=ts.isoformat(),
                    error_type=type(exc).__name__,
                )
                report.errors.append((ticker, ts, f"{type(exc).__name__}: {exc!s}"[:200]))

        logger.info(
            "outcome_cycle_done",
            evaluated=report.evaluated_count,
            pending=report.pending_count,
            abandoned=report.abandoned_count,
            errors=len(report.errors),
        )
        return report

    async def _evaluate_one(
        self,
        ticker: str,
        decision_timestamp: datetime,
        windows: list[OutcomeWindow],
        now: datetime,
        report: EvaluationReport,
    ) -> None:
        outcome = await self._store.get(ticker, decision_timestamp)
        if outcome is None:
            report.errors.append((ticker, decision_timestamp, "outcome_missing"))
            return

        updated_windows = dict(outcome.windows)
        for window in windows:
            try:
                new_metric = await self.evaluate_window(ticker, decision_timestamp, window, now=now)
            except SourceError as exc:
                report.errors.append((ticker, decision_timestamp, f"source: {str(exc)[:120]}"))
                continue
            updated_windows[window] = new_metric

            if new_metric.evaluated_at is None:
                report.pending_count += 1
            elif new_metric.price_at_target is None:
                report.abandoned_count += 1
            else:
                report.evaluated_count += 1

        new_outcome = self._finalize(outcome.model_copy(update={"windows": updated_windows}))
        await self._store.upsert(new_outcome)

    @staticmethod
    def _finalize(outcome: DecisionOutcome) -> DecisionOutcome:
        """Roll up window states into `is_complete` + `final_state`."""
        all_resolved = all(m.evaluated_at is not None for m in outcome.windows.values())
        if not all_resolved:
            return outcome.model_copy(update={"is_complete": False, "final_state": "pending"})
        any_abandoned = any(m.price_at_target is None for m in outcome.windows.values())
        return outcome.model_copy(
            update={
                "is_complete": True,
                "final_state": "abandoned" if any_abandoned else "evaluated",
            }
        )

    # ===== Misc =====

    @staticmethod
    def today_utc() -> date:
        return datetime.now(UTC).date()


__all__ = ["ABANDON_AFTER_DAYS", "EvaluationReport", "OutcomeEvaluator"]
