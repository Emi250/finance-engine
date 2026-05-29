"""Shared in-memory source stubs for `tests/scoring/`.

`build_minimal_sources(ticker)` returns deterministic (fred, yfin, openinsider)
mocks whose async methods produce small fixed payloads sufficient to run
`compute_decision()` end-to-end without any network access.

Lifted from `tests/unit/test_scoring_decision_engine.py` and trimmed to the
minimum surface area needed by the weights_override regression tests.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

from src.sources.openinsider import InsiderTransaction
from src.sources.yfinance_src import (
    CompanyInfo,
    EarningsHistory,
    EarningsSurprise,
    EpsTrend,
    PriceHistory,
    PricePoint,
    QuarterlyRevenue,
    ShortInterest,
    ValuationInfo,
)


def _daily(close: float, volume: int, ticker: str = "X", n: int = 60) -> PriceHistory:
    return PriceHistory(
        ticker=ticker,
        interval="1d",
        points=[
            PricePoint(
                date=date(2026, 1, 1) + timedelta(days=i),
                open=close,
                high=close,
                low=close,
                close=close,
                volume=volume,
            )
            for i in range(n)
        ],
    )


def _weekly(close: float, ticker: str = "X", n: int = 260) -> PriceHistory:
    return PriceHistory(
        ticker=ticker,
        interval="1wk",
        points=[
            PricePoint(
                date=date(2021, 1, 1) + timedelta(weeks=i),
                open=close,
                high=close,
                low=close,
                close=close,
                volume=10_000_000,
            )
            for i in range(n)
        ],
    )


def _make_fred_stub() -> MagicMock:
    stub = MagicMock()

    class _FredCtx:
        async def __aenter__(self) -> MagicMock:
            return MagicMock()

        async def __aexit__(self, *a: object) -> bool:
            return False

    stub.client = MagicMock(return_value=_FredCtx())

    from src.sources.fred import FredObservation, FredSeries

    def _series(value: float, sid: str) -> FredSeries:
        return FredSeries(
            series_id=sid,
            observations=[FredObservation(date=date(2026, 5, 1), value=value)],
        )

    stub.fetch_yield_curve_2s10s = AsyncMock(return_value=_series(0.45, "T10Y2Y"))
    stub.fetch_hy_spreads = AsyncMock(return_value=_series(3.2, "BAMLH0A0HYM2"))
    stub.fetch_nfci = AsyncMock(return_value=_series(-0.3, "NFCI"))
    stub.fetch_dgs10_latest = AsyncMock(return_value=4.3)
    return stub


def _make_yfin_stub(ticker: str = "X") -> MagicMock:
    daily = _daily(100.0, 10_000_000, ticker=ticker)
    weekly = _weekly(100.0, ticker=ticker)
    stub = MagicMock()
    stub.fetch_history = AsyncMock(
        side_effect=lambda ticker, period, interval, **kw: daily if interval == "1d" else weekly
    )
    stub.fetch_company_info = AsyncMock(
        return_value=CompanyInfo(ticker=ticker, market_cap=3_000_000_000_000)
    )
    stub.fetch_eps_trend = AsyncMock(
        return_value=EpsTrend(
            ticker=ticker, current_q_estimate=1.65, current_q_estimate_90d_ago=1.50
        )
    )
    stub.fetch_earnings_history = AsyncMock(
        return_value=EarningsHistory(
            ticker=ticker,
            quarters=[
                EarningsSurprise(
                    quarter_date=date(2026, 1, 25),
                    eps_actual=1.65,
                    eps_estimate=1.50,
                    surprise_pct=10.0,
                )
            ],
        )
    )
    stub.fetch_quarterly_revenue = AsyncMock(
        return_value=QuarterlyRevenue(
            ticker=ticker,
            quarters=[
                (date(2026, 1, 31), 100.0),
                (date(2025, 10, 31), 95.0),
                (date(2025, 7, 31), 90.0),
                (date(2025, 4, 30), 85.0),
                (date(2025, 1, 31), 80.0),
            ],
        )
    )
    stub.fetch_short_interest = AsyncMock(return_value=ShortInterest(ticker=ticker))
    stub.fetch_valuation_info = AsyncMock(return_value=ValuationInfo(ticker=ticker))
    stub.fetch_nearest_put_call_ratio = AsyncMock(return_value=None)
    stub.fetch_sector = AsyncMock(return_value="Technology")
    stub.fetch_current_price = AsyncMock(return_value=100.0)
    stub.fetch_vix = AsyncMock(return_value=_daily(16.5, 1_000_000, n=10))
    stub.fetch_dxy = AsyncMock(
        return_value=PriceHistory(
            ticker="DXY",
            interval="1d",
            points=[
                PricePoint(
                    date=date(2024, 1, 1) + timedelta(days=i),
                    open=100.0,
                    high=100.0,
                    low=100.0,
                    close=100.0,
                    volume=0,
                )
                for i in range(250)
            ],
        )
    )
    return stub


def _make_openinsider_stub(
    transactions: list[InsiderTransaction] | None = None,
) -> MagicMock:
    stub = MagicMock()
    stub.fetch_recent_transactions = AsyncMock(return_value=transactions or [])
    return stub


NOW = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)


def build_minimal_sources(
    ticker: str = "MSFT",
) -> tuple[MagicMock, MagicMock, MagicMock]:
    """Return `(fred, yfin, openinsider)` mocks for `compute_decision`.

    Deterministic + offline. Suitable for any test that needs an end-to-end
    decision but does not care about the actual scores — only the wiring.
    The yfinance payloads echo the supplied `ticker` so the embedded Pydantic
    models stay self-consistent under model_dump comparisons.
    """
    return _make_fred_stub(), _make_yfin_stub(ticker=ticker), _make_openinsider_stub()


__all__ = ["NOW", "build_minimal_sources"]
