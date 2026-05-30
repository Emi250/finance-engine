"""File-based JSONL store for `DecisionOutcome` rows.

Layout: `{base_dir}/outcomes/{TICKER}.jsonl`, one JSON object per line.
Cross-process safety via `filelock` — the rest of the codebase uses a
single-writer pattern, but the outcome evaluator + the synchronous
`ensure_outcome_exists` hook in the API may race on the same file, so
all reads and writes go through a per-ticker `.lock` sentinel.

Files stay small (≤ a few hundred lines per ticker over a year), so on
upsert we rewrite the whole file rather than maintaining a separate
index. That keeps the on-disk format trivially `cat`-able.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path

import structlog
from filelock import FileLock

from src.outcomes.models import DecisionOutcome, OutcomeWindow

logger = structlog.get_logger(__name__)


class OutcomeStore:
    """JSONL-backed per-ticker store for `DecisionOutcome`."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir / "outcomes"
        self._base_dir.mkdir(parents=True, exist_ok=True)

    # ===== Paths / locks =====

    def _path(self, ticker: str) -> Path:
        return self._base_dir / f"{ticker.upper()}.jsonl"

    def _lock(self, ticker: str) -> FileLock:
        return FileLock(str(self._path(ticker)) + ".lock")

    # ===== Sync helpers (run in threadpool) =====

    def _read_all_sync(self, ticker: str) -> list[DecisionOutcome]:
        path = self._path(ticker)
        if not path.exists():
            return []
        out: list[DecisionOutcome] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            out.append(DecisionOutcome.model_validate_json(stripped))
        return out

    def _write_all_sync(self, ticker: str, rows: list[DecisionOutcome]) -> None:
        path = self._path(ticker)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [r.model_dump_json() for r in rows]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def _upsert_sync(self, outcome: DecisionOutcome) -> None:
        ticker = outcome.ticker.upper()
        with self._lock(ticker):
            rows = self._read_all_sync(ticker)
            ts_key = outcome.decision_timestamp
            replaced = False
            for i, existing in enumerate(rows):
                if existing.decision_timestamp == ts_key:
                    rows[i] = outcome
                    replaced = True
                    break
            if not replaced:
                rows.append(outcome)
            self._write_all_sync(ticker, rows)
        logger.debug(
            "outcome_upserted",
            ticker=ticker,
            decision_ts=outcome.decision_timestamp.isoformat(),
            replaced=replaced,
        )

    # ===== Public async API =====

    async def upsert(self, outcome: DecisionOutcome) -> None:
        """Insert or replace the outcome for `(ticker, decision_timestamp)`."""
        await asyncio.to_thread(self._upsert_sync, outcome)

    async def get(self, ticker: str, decision_timestamp: datetime) -> DecisionOutcome | None:
        normalized = ticker.upper()

        def _get_sync() -> DecisionOutcome | None:
            with self._lock(normalized):
                for row in self._read_all_sync(normalized):
                    if row.decision_timestamp == decision_timestamp:
                        return row
            return None

        return await asyncio.to_thread(_get_sync)

    async def list_for_ticker(self, ticker: str) -> list[DecisionOutcome]:
        normalized = ticker.upper()

        def _list_sync() -> list[DecisionOutcome]:
            with self._lock(normalized):
                return self._read_all_sync(normalized)

        return await asyncio.to_thread(_list_sync)

    async def list_all_tickers(self) -> list[str]:
        """Tickers that currently have at least one outcome file on disk."""

        def _scan() -> list[str]:
            return sorted(p.stem for p in self._base_dir.glob("*.jsonl") if p.is_file())

        return await asyncio.to_thread(_scan)

    async def list_incomplete(self, now: datetime) -> list[tuple[str, datetime, OutcomeWindow]]:
        """Return `(ticker, decision_timestamp, window)` for matured-but-unevaluated windows.

        A window is "matured" when its `target_date` is on or before
        `now.date()` AND `evaluated_at is None`. The evaluator iterates
        this list, calls `evaluate_window` for each, and upserts.
        """
        today = now.date()
        tickers = await self.list_all_tickers()
        out: list[tuple[str, datetime, OutcomeWindow]] = []
        for ticker in tickers:
            rows = await self.list_for_ticker(ticker)
            for row in rows:
                if row.is_complete:
                    continue
                for window, metric in row.windows.items():
                    if metric.evaluated_at is not None:
                        continue
                    if metric.target_date <= today:
                        out.append((row.ticker, row.decision_timestamp, window))
        return out

    # ===== Debug / introspection =====

    def raw_path(self, ticker: str) -> Path:
        """Expose the on-disk JSONL path — used by tests and the verification script."""
        return self._path(ticker)

    @staticmethod
    def serialize_for_inspection(outcome: DecisionOutcome) -> str:
        """Pretty-print one outcome — used by ad-hoc inspection scripts."""
        return json.dumps(outcome.model_dump(mode="json"), indent=2, default=str)


__all__ = ["OutcomeStore"]
