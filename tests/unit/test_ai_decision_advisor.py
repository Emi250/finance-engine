"""Unit tests for `src.ai.decision_advisor`."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pytest_mock import MockerFixture
from src.ai.client import GeminiClient
from src.ai.decision_advisor import (
    format_macro_only_context,
    synthesize_macro_regime,
)
from src.config import settings
from src.scoring.base import LayerScore, PillarScore, Signal


def _layer1(
    score: float = 0.85,
    regime: str | None = "risk_on",
) -> LayerScore:
    now = datetime(2026, 5, 25, tzinfo=UTC)
    sig = Signal(
        name="yield_curve_2s10s",
        value=45.0,
        score=1.0,
        weight=0.2,
        source="fred:T10Y2Y",
        timestamp=now,
    )
    sig2 = Signal(
        name="hy_spreads",
        value=320.0,
        score=2.0,
        weight=0.2,
        source="fred:BAMLH0A0HYM2",
        timestamp=now,
    )
    pillar = PillarScore(
        pillar="macro_credit",
        score=1.5,
        weight=1.0,
        signals=[sig, sig2],
    )
    return LayerScore(
        layer="macro",
        score=score,
        weight=0.3,
        pillars=[pillar],
        regime=regime,
        computed_at=now,
    )


# ===== format_macro_only_context =====


def test_format_includes_layer_score_and_regime() -> None:
    layer = _layer1(score=0.85, regime="risk_on")
    ctx = format_macro_only_context(layer)

    assert "<scope>macro_only</scope>" in ctx
    assert "<layer_score>+0.85</layer_score>" in ctx
    assert "<regime>risk_on</regime>" in ctx
    assert "macro_credit" in ctx
    assert "yield_curve_2s10s" in ctx
    assert "hy_spreads" in ctx


def test_format_omits_regime_when_none() -> None:
    layer = _layer1(regime=None)
    ctx = format_macro_only_context(layer)

    assert "<regime>" not in ctx


def test_format_instructs_macro_only_focus() -> None:
    ctx = format_macro_only_context(_layer1())
    assert "FORMAT LOCK" in ctx
    assert "Omití referencias a tickers" in ctx


# ===== synthesize_macro_regime =====


@pytest.mark.asyncio
async def test_synthesize_macro_regime_calls_gemini_with_correct_config(
    mocker: MockerFixture,
) -> None:
    fake_client = mocker.MagicMock(spec=GeminiClient)
    fake_client.generate_text = mocker.AsyncMock(return_value="**Tesis principal**\nx")

    out = await synthesize_macro_regime(_layer1(), client=fake_client)

    assert out == "**Tesis principal**\nx"
    fake_client.generate_text.assert_awaited_once()
    kwargs = fake_client.generate_text.await_args.kwargs
    assert kwargs["model"] == settings.gemini_model_reasoning
    assert "synthesis layer" in kwargs["system"].lower()
    assert kwargs["temperature"] == 0.3
    assert kwargs["max_output_tokens"] == 4500
    assert "macro_only" in kwargs["prompt"]


@pytest.mark.asyncio
async def test_synthesize_macro_regime_constructs_default_client_if_none(
    mocker: MockerFixture,
) -> None:
    constructed = mocker.MagicMock(spec=GeminiClient)
    constructed.generate_text = mocker.AsyncMock(return_value="ok")
    ctor = mocker.patch("src.ai.decision_advisor.GeminiClient", return_value=constructed)

    out = await synthesize_macro_regime(_layer1())

    assert out == "ok"
    ctor.assert_called_once_with()
    constructed.generate_text.assert_awaited_once()
