"""Integration tests for the alerts + jobs HTTP surface."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from src.api.main import app
from src.api.routes import jobs as jobs_route
from src.db.models import ActionType as DBActionType
from src.db.models import Alert as DBAlert
from src.db.models import AlertSeverity, AlertStatus, AlertType
from src.db.models import Decision as DBDecision
from src.db.session import get_session

NOW = datetime(2026, 5, 28, 12, 0, tzinfo=UTC)


@pytest_asyncio.fixture
async def client(db_session: AsyncSession) -> AsyncIterator[AsyncClient]:
    async def _override_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_session] = _override_session
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


async def _seed_decision(session: AsyncSession, ticker: str = "MSFT") -> int:
    row = DBDecision(
        ticker=ticker,
        date=NOW.date(),
        total_score=0.0,
        action=DBActionType.HOLD,
        position_size=0.0,
    )
    session.add(row)
    await session.flush()
    return row.id


async def _seed_alert(
    session: AsyncSession,
    *,
    decision_id: int,
    ticker: str = "MSFT",
    alert_type: AlertType = AlertType.NEW_STRONG_SIGNAL,
    severity: AlertSeverity = AlertSeverity.HIGH,
    status: AlertStatus = AlertStatus.PENDING,
    created_at: datetime | None = None,
) -> DBAlert:
    row = DBAlert(
        ticker=ticker,
        decision_id=decision_id,
        alert_type=alert_type,
        severity=severity,
        payload={"hello": "world"},
        status=status,
    )
    session.add(row)
    await session.flush()
    if created_at is not None:
        row.created_at = created_at
    await session.commit()
    return row


@pytest.mark.asyncio
async def test_alerts_test_endpoint_503_when_not_configured(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Force unconfigured client via the settings.
    from pydantic import SecretStr
    from src.config import settings

    monkeypatch.setattr(settings, "telegram_bot_token", SecretStr(""))
    monkeypatch.setattr(settings, "telegram_chat_id", "")

    resp = await client.post("/alerts/test")
    assert resp.status_code == 503
    assert "Telegram is not configured" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_jobs_watchlist_run_with_mocked_pipeline(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive the watchlist endpoint with a stub pipeline so no network is needed."""
    from src.jobs.watchlist import RunSummary, TickerOutcome

    fake_summary = RunSummary(
        started_at=NOW,
        finished_at=NOW,
        duration_seconds=0.01,
        tickers_processed=1,
        decisions_created=1,
        alerts_enqueued=1,
        alerts_sent=1,
        outcomes=[
            TickerOutcome(
                ticker="MSFT",
                ok=True,
                decision_action="STRONG_BUY",
                total_score=1.8,
                alerts_enqueued=1,
            )
        ],
    )

    async def _fake_run(_session_factory: Any) -> RunSummary:
        return fake_summary

    monkeypatch.setattr(jobs_route, "scheduled_watchlist_run", _fake_run)

    resp = await client.post("/jobs/watchlist_run")
    assert resp.status_code == 200
    body = resp.json()
    assert body["tickers_processed"] == 1
    assert body["alerts_sent"] == 1
    assert body["outcomes"][0]["ticker"] == "MSFT"


@pytest.mark.asyncio
async def test_list_alerts_pagination(client: AsyncClient, db_session: AsyncSession) -> None:
    decision_id = await _seed_decision(db_session)
    for i in range(5):
        await _seed_alert(
            db_session,
            decision_id=decision_id,
            created_at=NOW - timedelta(minutes=i),
        )

    resp = await client.get("/alerts?limit=2")
    assert resp.status_code == 200
    rows = resp.json()
    assert len(rows) == 2
    # Newest first.
    assert rows[0]["created_at"] >= rows[1]["created_at"]

    resp_full = await client.get("/alerts?limit=10")
    assert len(resp_full.json()) == 5


@pytest.mark.asyncio
async def test_list_alerts_filters_by_ticker_and_status(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    deci_msft = await _seed_decision(db_session, "MSFT")
    deci_nvda = await _seed_decision(db_session, "NVDA")
    await _seed_alert(db_session, decision_id=deci_msft, ticker="MSFT", status=AlertStatus.SENT)
    await _seed_alert(db_session, decision_id=deci_msft, ticker="MSFT", status=AlertStatus.PENDING)
    await _seed_alert(db_session, decision_id=deci_nvda, ticker="NVDA", status=AlertStatus.SENT)

    resp = await client.get("/alerts?ticker=MSFT&status=SENT")
    assert resp.status_code == 200
    rows = resp.json()
    assert len(rows) == 1
    assert rows[0]["ticker"] == "MSFT"
    assert rows[0]["status"] == "SENT"
