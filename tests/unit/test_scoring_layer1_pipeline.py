"""Unit tests for `src.scoring.layer1_pipeline` — manual ISM PMI wiring.

`fetch_layer1_raw_values` reads `settings.ism_pmi_manual` for the one Layer 1
signal that has no free data source (SPEC §5). These tests confirm the manual
value flows through and that the absence (None) path is preserved.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock

import pytest
from src.scoring import layer1_pipeline
from src.scoring.layer1_pipeline import fetch_layer1_raw_values
from src.sources.fred import FredObservation, FredSeries
from src.sources.yfinance_src import PriceHistory, PricePoint


def _fred_stub() -> MagicMock:
    stub = MagicMock()

    class _Ctx:
        async def __aenter__(self) -> object:
            return MagicMock()

        async def __aexit__(self, *_a: object) -> bool:
            return False

    stub.client = MagicMock(return_value=_Ctx())

    def _series(value: float, sid: str) -> FredSeries:
        return FredSeries(
            series_id=sid, observations=[FredObservation(date=date(2026, 5, 1), value=value)]
        )

    stub.fetch_yield_curve_2s10s = AsyncMock(return_value=_series(0.45, "T10Y2Y"))
    stub.fetch_hy_spreads = AsyncMock(return_value=_series(3.2, "BAMLH0A0HYM2"))
    stub.fetch_nfci = AsyncMock(return_value=_series(-0.3, "NFCI"))
    return stub


def _yfin_stub() -> MagicMock:
    stub = MagicMock()
    vix = PriceHistory(
        ticker="^VIX",
        interval="1d",
        points=[
            PricePoint(date=date(2026, 5, 1), open=16.0, high=16.0, low=16.0, close=16.0, volume=0)
        ],
    )
    dxy = PriceHistory(
        ticker="DXY",
        interval="1d",
        points=[
            PricePoint(
                date=date(2025, 1, 1),
                open=100.0,
                high=100.0,
                low=100.0,
                close=100.0,
                volume=0,
            )
        ]
        * 250,
    )
    stub.fetch_vix = AsyncMock(return_value=vix)
    stub.fetch_dxy = AsyncMock(return_value=dxy)
    return stub


@pytest.mark.asyncio
async def test_manual_ism_flows_into_raw_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layer1_pipeline.settings, "ism_pmi_manual", 52.0)
    raw = await fetch_layer1_raw_values(_fred_stub(), _yfin_stub())
    assert raw["ism_pmi"] == 52.0


@pytest.mark.asyncio
async def test_absent_manual_ism_stays_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layer1_pipeline.settings, "ism_pmi_manual", None)
    raw = await fetch_layer1_raw_values(_fred_stub(), _yfin_stub())
    assert raw["ism_pmi"] is None
