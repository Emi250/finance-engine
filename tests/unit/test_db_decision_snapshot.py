"""DB round-trip tests for the `decisions` snapshot model.

Backed by an in-memory aiosqlite DB (see the `db_session` fixture in
`tests/conftest.py`); JSONB falls back to JSON on SQLite via the variant
defined in `src/db/models.py`. Tests focus on the SPEC §14 fields added
by the snapshot migration and on the schema-vs-models contract.
"""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from src.db.models import ActionType as DBActionType
from src.db.models import Decision as DBDecision

# Repo root for invoking alembic. `tests/unit/test_db_decision_snapshot.py`
# → parents[2] is the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_decision_row(**overrides: object) -> DBDecision:
    base: dict[str, object] = {
        "ticker": "MSFT",
        "date": date(2026, 5, 28),
        "total_score": 0.6,
        "action": DBActionType.ACCUMULATE,
        "position_size": 5.0,
    }
    base.update(overrides)
    return DBDecision(**base)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_create_all_applies_clean_on_test_db(db_session: AsyncSession) -> None:
    """The conftest fixture ran `Base.metadata.create_all` — verify the
    `decisions` table is queryable (an empty SELECT is enough)."""
    result = await db_session.execute(select(DBDecision))
    assert result.scalars().all() == []


@pytest.mark.asyncio
async def test_insert_and_read_roundtrip_with_all_snapshot_fields(
    db_session: AsyncSession,
) -> None:
    """All new SPEC §14 columns survive a write+read cycle."""
    row = _make_decision_row(
        layer1_score=0.4,
        layer2_score=0.7,
        layer3_score=0.5,
        pillar_scores={
            "smart_money": 0.5,
            "earnings_momentum": 1.0,
            "valuation": 0.3,
        },
        pre_overlay_action=DBActionType.BUY,
        pillars_active=4,
        entry_price=412.50,
        reasoning_md="# Why ACCUMULATE\n\n...",
        raw_signals={"macro_regime": "expansion", "rsi_weekly": 56.2},
        portfolio_snapshot={
            "cash": 50_000.0,
            "positions": {
                "MSFT": {"ticker": "MSFT", "shares": 25, "cost_basis": 380.0},
            },
        },
        app_version="0.1.0",
    )
    db_session.add(row)
    await db_session.commit()

    fetched = (await db_session.execute(select(DBDecision))).scalar_one()
    assert fetched.ticker == "MSFT"
    assert float(fetched.entry_price) == pytest.approx(412.50)
    assert float(fetched.layer2_score) == pytest.approx(0.7)
    assert fetched.pillar_scores == {
        "smart_money": 0.5,
        "earnings_momentum": 1.0,
        "valuation": 0.3,
    }
    assert fetched.pre_overlay_action == DBActionType.BUY
    assert fetched.portfolio_snapshot["cash"] == 50_000.0
    assert fetched.portfolio_snapshot["positions"]["MSFT"]["shares"] == 25
    assert fetched.raw_signals["macro_regime"] == "expansion"
    assert fetched.pillars_active == 4
    assert fetched.app_version == "0.1.0"
    assert fetched.reasoning_md == "# Why ACCUMULATE\n\n..."


@pytest.mark.asyncio
async def test_pre_overlay_action_diverges_from_action_when_overlay_overrode(
    db_session: AsyncSession,
) -> None:
    """When the risk overlay forces a downgrade (e.g. stop-loss), the
    snapshot must preserve BOTH the original action and the post-overlay
    one — otherwise the audit chain is broken."""
    row = _make_decision_row(
        action=DBActionType.SELL,  # forced by stop_loss_triggered
        pre_overlay_action=DBActionType.ACCUMULATE,  # what scoring said
        position_size=-100.0,
    )
    db_session.add(row)
    await db_session.commit()

    fetched = (await db_session.execute(select(DBDecision))).scalar_one()
    assert fetched.action == DBActionType.SELL
    assert fetched.pre_overlay_action == DBActionType.ACCUMULATE
    assert fetched.action != fetched.pre_overlay_action


@pytest.mark.asyncio
async def test_reasoning_md_null_persists_as_null(db_session: AsyncSession) -> None:
    """Synthesis is optional — when skipped, reasoning_md should be NULL,
    not the empty string (so callers can branch on `is None`)."""
    row = _make_decision_row(reasoning_md=None)
    db_session.add(row)
    await db_session.commit()

    fetched = (await db_session.execute(select(DBDecision))).scalar_one()
    assert fetched.reasoning_md is None


def test_alembic_autogenerate_post_migration_shows_zero_diffs() -> None:
    """Hard contract: the SQLAlchemy models must match the applied Alembic
    schema. If anyone adds a model column without a migration (or vice
    versa) this test fails loudly.

    Requires a working Postgres `database_url_sync` (the Alembic
    target). Skipped if the DB isn't reachable so the suite stays
    runnable on CI runners without Postgres.
    """
    pytest.importorskip("psycopg2")

    # Probe the DB; skip cleanly if it's unreachable.
    try:
        import psycopg2
        from src.config import settings

        with psycopg2.connect(settings.database_url_sync) as _conn:
            pass
    except Exception as exc:  # pragma: no cover - env-dependent skip
        pytest.skip(f"alembic autogenerate requires reachable Postgres ({exc})")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "revision",
            "--autogenerate",
            "-m",
            "_zero_diff_check",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"alembic failed: {proc.stderr}"

    # Find the generated revision file from stdout — alembic prints
    # "Generating <path> ... done".
    match = re.search(r"Generating\s+(\S+\.py)", proc.stdout + proc.stderr)
    assert match, f"could not locate generated migration in output: {proc.stdout}\n{proc.stderr}"
    generated = Path(match.group(1))
    try:
        body = generated.read_text(encoding="utf-8")
        # An empty diff produces `pass` bodies in both upgrade() and downgrade().
        # Strict check: there must be ZERO op.* calls.
        assert "op." not in body, (
            f"alembic detected schema drift — generated migration contains ops:\n{body}"
        )
    finally:
        if generated.exists():
            generated.unlink()
