"""Manual verification for prompt 17 -- outcome tracking.

Spins the real FastAPI app against an in-memory SQLite + a tmp `.data/`
JSONL store, plants 2 backdated DBDecision rows for MSFT, and exercises
the full outcomes surface (`POST /outcomes/evaluate`, `GET
/tickers/MSFT/outcomes`, `GET /outcomes/summary`).

The yfinance source is stubbed with deterministic prices -- running
against real Yahoo would be (a) slow and (b) non-deterministic depending
on what year the user is in. The point of this script is to demonstrate
the full pipeline end-to-end, not to validate live data.

Usage: `python tools/verify_outcomes_prompt17.py`
Prints every artifact the prompt asks for: EvaluationReport, the 95d
decision's filled windows, the 35d decision's mixed state, the summary
JSON, and on-disk file confirmation.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from src.api import dependencies
from src.api.main import app
from src.db.models import ActionType as DBActionType
from src.db.models import Base
from src.db.models import Decision as DBDecision
from src.db.session import get_session
from src.outcomes.evaluator import OutcomeEvaluator
from src.outcomes.models import OutcomeWindow
from src.outcomes.store import OutcomeStore

VERIFY_DIR = Path(".data_verify_prompt17")
OUTCOMES_DIR = VERIFY_DIR / "outcomes"


def _make_yf_stub() -> Any:
    """Deterministic price fetcher: ticker +X% per window, SPY +2% across the period."""
    prices: dict[tuple[str, date], tuple[Decimal, date] | None] = {}

    def _register(
        ticker: str, decision_ts: datetime, entry: float, returns: dict[OutcomeWindow, float]
    ) -> None:
        anchor = decision_ts.date()
        prices[("SPY", anchor)] = (Decimal("500"), anchor)
        for window, ret_pct in returns.items():
            target = anchor + timedelta(days=window.days)
            close = Decimal(str(round(entry * (1 + ret_pct), 4)))
            prices[(ticker.upper(), target)] = (close, target)
            spy_target_close = Decimal(str(round(500 * (1 + 0.02 * (window.days / 30)), 4)))
            prices[("SPY", target)] = (spy_target_close, target)

    stub = MagicMock()

    async def _fetch(ticker: str, target: date) -> tuple[Decimal, date] | None:
        return prices.get((ticker.upper(), target))

    stub.fetch_price_at_date = _fetch
    stub._register = _register
    return stub


async def main() -> None:
    if VERIFY_DIR.exists():
        shutil.rmtree(VERIFY_DIR)
    OUTCOMES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Prompt 17 -- Outcome tracking verification")
    print("=" * 72)
    print(f"Base dir       : {VERIFY_DIR}")
    print(f"Outcomes dir   : {OUTCOMES_DIR}")

    # ---- In-memory SQLite for decisions; tmp JSONL for outcomes ----
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    store = OutcomeStore(VERIFY_DIR)
    yf_stub = _make_yf_stub()
    evaluator = OutcomeEvaluator(store, yf_stub, session_factory)

    # ---- Plant 2 backdated decisions ----
    now = datetime.now(UTC)
    ts_95 = now - timedelta(days=95)
    ts_35 = now - timedelta(days=35)
    print("\nPlanted decisions for MSFT:")
    print(f"  - backdate 95d -> ts = {ts_95.isoformat()}")
    print(f"  - backdate 35d -> ts = {ts_35.isoformat()}")

    async with session_factory() as session:
        for ts, entry, action in [
            (ts_95, 400.0, DBActionType.STRONG_BUY),
            (ts_35, 410.0, DBActionType.BUY),
        ]:
            row = DBDecision(
                ticker="MSFT",
                date=ts.date(),
                total_score=1.6 if action == DBActionType.STRONG_BUY else 0.9,
                action=action,
                pre_overlay_action=action,
                position_size=10.0,
                entry_price=entry,
                pillar_scores={"smart_money": 0.7, "valuation": -0.1, "earnings_momentum": 0.5},
                created_at=ts,
            )
            session.add(row)
        await session.commit()

    yf_stub._register(
        "MSFT",
        ts_95,
        400.0,
        {OutcomeWindow.D30: 0.05, OutcomeWindow.D60: 0.09, OutcomeWindow.D90: 0.12},
    )
    yf_stub._register(
        "MSFT",
        ts_35,
        410.0,
        {OutcomeWindow.D30: 0.04, OutcomeWindow.D60: 0.07, OutcomeWindow.D90: 0.10},
    )

    # Wire the FastAPI app to use our test fixtures.
    async def _override_session() -> Any:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[dependencies.get_outcome_store] = lambda: store
    app.dependency_overrides[dependencies.get_outcome_evaluator] = lambda: evaluator
    app.dependency_overrides[dependencies.get_yfinance_source] = lambda: yf_stub

    # Seed outcome skeletons (normally done by /decision?persist=true).
    await evaluator.ensure_outcome_exists("MSFT", ts_95)
    await evaluator.ensure_outcome_exists("MSFT", ts_35)

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://verify") as ac:
        # 1. POST /outcomes/evaluate
        resp = await ac.post("/outcomes/evaluate")
        print("\n" + "-" * 72)
        print("POST /outcomes/evaluate -> EvaluationReport")
        print("-" * 72)
        print(json.dumps(resp.json(), indent=2))

        # 2. GET /tickers/MSFT/outcomes
        resp = await ac.get("/tickers/MSFT/outcomes?limit=10")
        outcomes_json = resp.json()
        print("\n" + "-" * 72)
        print("GET /tickers/MSFT/outcomes?limit=10")
        print("-" * 72)
        # Show one outcome at a time for readability.
        for outcome in outcomes_json:
            print(f"\n*** ticker={outcome['ticker']} decision_ts={outcome['decision_timestamp']}")
            print(f"    action_at_decision={outcome['action_at_decision']}")
            print(f"    pre_overlay_action={outcome['pre_overlay_action']}")
            print(f"    entry_price={outcome['entry_price']}")
            print(f"    is_complete={outcome['is_complete']}  final_state={outcome['final_state']}")
            for window_key, metric in outcome["windows"].items():
                print(f"    [{window_key}]")
                print(
                    f"        target_date={metric['target_date']}  evaluated_at={metric['evaluated_at']}"
                )
                print(
                    f"        price_at_target={metric['price_at_target']}  return_pct={metric['return_pct']}"
                )
                print(
                    f"        spy_return_pct={metric['spy_return_pct']}  alpha_pct={metric['alpha_pct']}  hit={metric['hit']}"
                )

        # 3. GET /outcomes/summary (no filter -- bucketed by action)
        resp = await ac.get("/outcomes/summary")
        print("\n" + "-" * 72)
        print("GET /outcomes/summary  (bucketed by action)")
        print("-" * 72)
        print(json.dumps(resp.json(), indent=2))

        # 4. GET /outcomes/summary?action=STRONG_BUY&window=D30
        resp = await ac.get("/outcomes/summary?action=STRONG_BUY&window=D30")
        print("\n" + "-" * 72)
        print("GET /outcomes/summary?action=STRONG_BUY&window=D30")
        print("-" * 72)
        print(json.dumps(resp.json(), indent=2))

    app.dependency_overrides.clear()

    # 5. Confirm files
    msft_jsonl = OUTCOMES_DIR / "MSFT.jsonl"
    print("\n" + "-" * 72)
    print("On-disk verification")
    print("-" * 72)
    print(f"{msft_jsonl} exists: {msft_jsonl.exists()}")
    if msft_jsonl.exists():
        size_bytes = msft_jsonl.stat().st_size
        line_count = sum(
            1 for _ in msft_jsonl.read_text(encoding="utf-8").splitlines() if _.strip()
        )
        print(f"  size={size_bytes}B  lines={line_count}")
    print("\nDecisions live in the DB (`decisions` table), NOT in .data/decisions/.")
    print("The verification script uses an in-memory SQLite DB so no Postgres file")
    print("is written; in prod the DB rows are independent of this script's outcomes file.")

    await engine.dispose()
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
