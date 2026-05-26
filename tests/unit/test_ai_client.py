"""Unit tests for `src.ai.client.GeminiClient`.

External SDK (`google-genai`) is mocked via `pytest-mock` (`mocker` fixture).
Real network calls are never made.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors, types
from pydantic import SecretStr
from pytest_mock import MockerFixture
from src.ai import client as client_module
from src.ai.client import AIClientError, GeminiClient
from src.config import settings


@pytest.fixture
def fast_retry(mocker: MockerFixture) -> None:
    """Collapse the retry waits so tests don't sit on real backoff."""
    mocker.patch.object(client_module, "RETRY_WAIT_MIN", 0.001)
    mocker.patch.object(client_module, "RETRY_WAIT_MAX", 0.005)
    mocker.patch.object(client_module, "RETRY_AFTER_CAP", 0.01)


@pytest.fixture
def gemini(mocker: MockerFixture, fast_retry: None) -> GeminiClient:
    """A GeminiClient with the underlying SDK Client stubbed via pytest-mock.

    The `genai.Client` constructor is replaced with a `MagicMock` factory that
    returns a single stub whose `aio.models.generate_content` is an `AsyncMock`
    — tests configure `.return_value` / `.side_effect` on that mock.
    """
    mocker.patch.object(settings, "google_api_key", SecretStr("test-key"))

    fake_sdk_client = mocker.MagicMock()
    fake_sdk_client.aio.models.generate_content = mocker.AsyncMock()
    mocker.patch.object(client_module.genai, "Client", return_value=fake_sdk_client)

    return GeminiClient()


def _make_text_response(
    text: str, *, prompt_tokens: int = 100, output_tokens: int = 25
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        function_calls=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
        ),
    )


def _make_tool_response(args: dict, name: str = "do_thing") -> SimpleNamespace:
    return SimpleNamespace(
        text=None,
        function_calls=[SimpleNamespace(name=name, args=args)],
        usage_metadata=SimpleNamespace(prompt_token_count=50, candidates_token_count=10),
    )


def _api_error(code: int, *, retry_after: str | None = None) -> errors.APIError:
    """Build a real genai.errors.APIError with an httpx.Response carrying headers."""
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    resp = httpx.Response(
        status_code=code,
        headers=headers,
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com/x"),
    )
    return errors.APIError(
        code=code, response_json={"error": {"message": f"http {code}"}}, response=resp
    )


# ===== Constructor =====


def test_missing_api_key_raises(mocker: MockerFixture) -> None:
    mocker.patch.object(settings, "google_api_key", SecretStr(""))
    with pytest.raises(AIClientError, match="GOOGLE_API_KEY"):
        GeminiClient()


def test_explicit_api_key_overrides_env(mocker: MockerFixture) -> None:
    mocker.patch.object(settings, "google_api_key", SecretStr(""))
    sdk_ctor = mocker.patch.object(client_module.genai, "Client", return_value=mocker.MagicMock())

    GeminiClient(api_key="explicit-key")

    sdk_ctor.assert_called_once_with(api_key="explicit-key")


# ===== generate_text =====


@pytest.mark.asyncio
async def test_generate_text_returns_text(gemini: GeminiClient) -> None:
    gemini._client.aio.models.generate_content.return_value = _make_text_response(  # type: ignore[attr-defined]
        "**Tesis principal**\nFoo."
    )

    out = await gemini.generate_text(
        model="gemini-2.5-pro",
        system="be terse",
        prompt="explain NVDA",
    )

    assert out == "**Tesis principal**\nFoo."
    call = gemini._client.aio.models.generate_content.await_args  # type: ignore[attr-defined]
    assert call.kwargs["model"] == "gemini-2.5-pro"
    assert call.kwargs["contents"] == "explain NVDA"
    cfg: types.GenerateContentConfig = call.kwargs["config"]
    assert cfg.system_instruction == "be terse"


@pytest.mark.asyncio
async def test_generate_text_forwards_extra_config(gemini: GeminiClient) -> None:
    gemini._client.aio.models.generate_content.return_value = _make_text_response("ok")  # type: ignore[attr-defined]

    await gemini.generate_text(
        model="gemini-2.5-pro",
        system=None,
        prompt="hi",
        temperature=0.3,
        max_output_tokens=1500,
    )

    cfg: types.GenerateContentConfig = (
        gemini._client.aio.models.generate_content.await_args.kwargs["config"]  # type: ignore[attr-defined]
    )
    assert cfg.temperature == 0.3
    assert cfg.max_output_tokens == 1500
    assert cfg.system_instruction is None


@pytest.mark.asyncio
async def test_generate_text_handles_empty_text(gemini: GeminiClient) -> None:
    gemini._client.aio.models.generate_content.return_value = SimpleNamespace(  # type: ignore[attr-defined]
        text=None, function_calls=None, usage_metadata=None
    )
    out = await gemini.generate_text(model="m", system=None, prompt="x")
    assert out == ""


# ===== generate_with_tool =====


@pytest.mark.asyncio
async def test_generate_with_tool_returns_args(gemini: GeminiClient) -> None:
    gemini._client.aio.models.generate_content.return_value = _make_tool_response(  # type: ignore[attr-defined]
        args={"firm": "MS", "ticker": "NVDA", "action": "upgrade"},
        name="extract_analyst_call",
    )

    decl = types.FunctionDeclaration(
        name="extract_analyst_call",
        description="extract analyst call",
        parameters={"type": "object", "properties": {}},
    )
    args = await gemini.generate_with_tool(
        model="gemini-2.5-flash",
        system="extract structured data",
        prompt="MS upgrades NVDA to Buy",
        tool=decl,
    )

    assert args == {"firm": "MS", "ticker": "NVDA", "action": "upgrade"}

    cfg: types.GenerateContentConfig = (
        gemini._client.aio.models.generate_content.await_args.kwargs["config"]  # type: ignore[attr-defined]
    )
    assert cfg.tool_config is not None
    fcc = cfg.tool_config.function_calling_config
    assert fcc is not None
    assert fcc.mode == "ANY"
    assert fcc.allowed_function_names == ["extract_analyst_call"]


@pytest.mark.asyncio
async def test_generate_with_tool_accepts_prebuilt_tool(gemini: GeminiClient) -> None:
    gemini._client.aio.models.generate_content.return_value = _make_tool_response(  # type: ignore[attr-defined]
        args={"x": 1}, name="foo"
    )

    tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(name="foo", description="d", parameters={"type": "object"})
        ]
    )
    args = await gemini.generate_with_tool(model="m", system=None, prompt="p", tool=tool)
    assert args == {"x": 1}


@pytest.mark.asyncio
async def test_generate_with_tool_raises_when_no_function_call(
    gemini: GeminiClient,
) -> None:
    gemini._client.aio.models.generate_content.return_value = SimpleNamespace(  # type: ignore[attr-defined]
        text="prose instead", function_calls=[], usage_metadata=None
    )
    decl = types.FunctionDeclaration(name="foo", description="d", parameters={"type": "object"})

    with pytest.raises(AIClientError, match="no function call"):
        await gemini.generate_with_tool(model="m", system=None, prompt="p", tool=decl)


# ===== Retry behavior =====


@pytest.mark.asyncio
async def test_retries_on_429_then_succeeds(gemini: GeminiClient) -> None:
    gemini._client.aio.models.generate_content.side_effect = [  # type: ignore[attr-defined]
        _api_error(429),
        _make_text_response("eventually ok"),
    ]

    out = await gemini.generate_text(model="m", system=None, prompt="x")

    assert out == "eventually ok"
    assert gemini._client.aio.models.generate_content.await_count == 2  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_retries_on_5xx(gemini: GeminiClient) -> None:
    gemini._client.aio.models.generate_content.side_effect = [  # type: ignore[attr-defined]
        _api_error(503),
        _api_error(502),
        _make_text_response("recovered"),
    ]

    out = await gemini.generate_text(model="m", system=None, prompt="x")

    assert out == "recovered"
    assert gemini._client.aio.models.generate_content.await_count == 3  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_does_not_retry_on_4xx_other_than_429_and_408(
    gemini: GeminiClient,
) -> None:
    gemini._client.aio.models.generate_content.side_effect = _api_error(400)  # type: ignore[attr-defined]

    with pytest.raises(AIClientError):
        await gemini.generate_text(model="m", system=None, prompt="x")

    assert gemini._client.aio.models.generate_content.await_count == 1  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_exhausts_retries_and_raises(gemini: GeminiClient) -> None:
    gemini._client.aio.models.generate_content.side_effect = _api_error(503)  # type: ignore[attr-defined]

    with pytest.raises(AIClientError, match="generate_text failed"):
        await gemini.generate_text(model="m", system=None, prompt="x")

    assert gemini._client.aio.models.generate_content.await_count == 3  # type: ignore[attr-defined]


def _capture_async_sleeps(mocker: MockerFixture) -> list[float]:
    """Patch `asyncio.sleep` to record each call without actually sleeping."""
    import asyncio

    waits: list[float] = []
    real_sleep = asyncio.sleep

    async def _fake(seconds: float) -> None:
        waits.append(seconds)
        await real_sleep(0)

    mocker.patch.object(asyncio, "sleep", side_effect=_fake)
    return waits


@pytest.mark.asyncio
async def test_respects_retry_after_header_on_429(
    mocker: MockerFixture, gemini: GeminiClient
) -> None:
    """When Retry-After is present, the next wait must come from the header."""
    mocker.patch.object(client_module, "RETRY_AFTER_CAP", 0.05)
    waits = _capture_async_sleeps(mocker)

    gemini._client.aio.models.generate_content.side_effect = [  # type: ignore[attr-defined]
        _api_error(429, retry_after="0.03"),
        _make_text_response("ok"),
    ]

    out = await gemini.generate_text(model="m", system=None, prompt="x")

    assert out == "ok"
    # We slept once with ~0.03s (from header), not the exp-backoff floor.
    assert any(abs(w - 0.03) < 1e-6 for w in waits), waits


@pytest.mark.asyncio
async def test_retry_after_is_capped(mocker: MockerFixture, gemini: GeminiClient) -> None:
    mocker.patch.object(client_module, "RETRY_AFTER_CAP", 0.02)
    waits = _capture_async_sleeps(mocker)

    gemini._client.aio.models.generate_content.side_effect = [  # type: ignore[attr-defined]
        _api_error(429, retry_after="99"),
        _make_text_response("ok"),
    ]

    await gemini.generate_text(model="m", system=None, prompt="x")

    assert waits, "expected at least one sleep"
    assert max(waits) <= 0.02 + 1e-6


# ===== Logging =====

# Strips ANSI color codes — when src.api.main is imported by other tests it
# reconfigures structlog with the dev ConsoleRenderer (which emits ANSI),
# so plain substring assertions need to ignore those escape sequences.
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(s: str) -> str:
    return _ANSI_RE.sub("", s)


@pytest.mark.asyncio
async def test_logs_tokens_and_latency_on_success(
    gemini: GeminiClient, capsys: pytest.CaptureFixture[str]
) -> None:
    gemini._client.aio.models.generate_content.return_value = _make_text_response(  # type: ignore[attr-defined]
        "ok", prompt_tokens=123, output_tokens=45
    )

    await gemini.generate_text(model="gemini-2.5-pro", system=None, prompt="x")

    out = _strip_ansi(capsys.readouterr().out)
    assert "ai_call_ok" in out
    assert "tokens_in=123" in out
    assert "tokens_out=45" in out
    assert "latency_s" in out
    assert "model=gemini-2.5-pro" in out


@pytest.mark.asyncio
async def test_logs_error_on_terminal_failure(
    gemini: GeminiClient, capsys: pytest.CaptureFixture[str]
) -> None:
    gemini._client.aio.models.generate_content.side_effect = _api_error(400)  # type: ignore[attr-defined]

    with pytest.raises(AIClientError):
        await gemini.generate_text(model="m", system=None, prompt="x")

    out = _strip_ansi(capsys.readouterr().out)
    assert "ai_call_failed" in out
    assert "status_code=400" in out
