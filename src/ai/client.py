"""Async wrapper around the google-genai SDK (SPEC.md §9).

Exposes two high-level operations:

- `generate_text(...)` — plain text generation with optional system instruction.
- `generate_with_tool(...)` — forced function call (`mode="ANY"`), returns the
  decoded `args` dict for the single tool the model is allowed to invoke.

Runtime:
- Retry with tenacity: 3 attempts, exponential backoff between 2-10s.
- On retryable errors that carry a `Retry-After` header (429/503), the header
  value overrides the exponential backoff for the next sleep.
- Structured logging (`structlog`) per call: model, tokens in/out, latency,
  success/error. No raw prompt contents are logged.
"""

from __future__ import annotations

import time
from typing import Any

import structlog
from google import genai
from google.genai import types
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.config import settings

logger = structlog.get_logger(__name__)


# Retry budget — kept module-level so tests can monkeypatch for fast runs.
RETRY_ATTEMPTS: int = 3
RETRY_WAIT_MIN: float = 2.0
RETRY_WAIT_MAX: float = 10.0
RETRY_AFTER_CAP: float = 60.0


class AIClientError(Exception):
    """Wraps any AI-layer failure after retries are exhausted."""


# ===== Retry helpers =====


def _extract_status_code(exc: BaseException) -> int | None:
    """Best-effort extraction of an HTTP status code from a google-genai error."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        val = getattr(response, "status_code", None)
        if isinstance(val, int):
            return val
    return None


def _extract_retry_after(exc: BaseException) -> float | None:
    """Return Retry-After seconds if the error response carries the header."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw: Any = None
    if hasattr(headers, "get"):
        raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _is_retryable(exc: BaseException) -> bool:
    """Retry on 408/429/5xx and on transport-level failures."""
    if isinstance(exc, AIClientError):
        return False
    code = _extract_status_code(exc)
    if code is not None:
        if code in (408, 429):
            return True
        return 500 <= code < 600
    return isinstance(exc, TimeoutError | ConnectionError)


# ===== Client =====


class GeminiClient:
    """Async Gemini client with retry + structured logging.

    The underlying `genai.Client` exposes async methods under `.aio`. We never
    call the sync methods — every call goes through `client.aio.models.*`.
    """

    def __init__(self, api_key: str | None = None) -> None:
        resolved = api_key or settings.google_api_key.get_secret_value()
        if not resolved:
            raise AIClientError("GOOGLE_API_KEY is not configured")
        self._client = genai.Client(api_key=resolved)
        self.logger = logger.bind(component="gemini_client")

    async def generate_text(
        self,
        model: str,
        system: str | None,
        prompt: str,
        **config: Any,
    ) -> str:
        """Generate plain text. Extra kwargs are forwarded to `GenerateContentConfig`."""
        gen_config = types.GenerateContentConfig(
            system_instruction=system,
            **config,
        )
        response = await self._call_with_retry(
            op_name="generate_text",
            model=model,
            contents=prompt,
            config=gen_config,
        )
        return response.text or ""

    async def generate_with_tool(
        self,
        model: str,
        system: str | None,
        prompt: str,
        tool: types.Tool | types.FunctionDeclaration,
        **config: Any,
    ) -> dict[str, Any]:
        """Force the model to call `tool` and return the decoded `args` dict.

        Accepts either a fully-built `Tool` or a single `FunctionDeclaration`
        (which is wrapped automatically). `tool_choice` is enforced via
        `function_calling_config(mode="ANY", allowed_function_names=...)`.
        """
        if isinstance(tool, types.FunctionDeclaration):
            tool_obj = types.Tool(function_declarations=[tool])
            allowed = [tool.name] if tool.name else []
        else:
            tool_obj = tool
            allowed = [fd.name for fd in (tool.function_declarations or []) if fd.name]

        gen_config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[tool_obj],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY",
                    allowed_function_names=allowed,
                )
            ),
            **config,
        )
        response = await self._call_with_retry(
            op_name="generate_with_tool",
            model=model,
            contents=prompt,
            config=gen_config,
        )

        function_calls = response.function_calls or []
        if not function_calls:
            raise AIClientError(f"Model returned no function call (expected one of {allowed})")
        return dict(function_calls[0].args or {})

    # ===== Internals =====

    async def _call_with_retry(
        self,
        *,
        op_name: str,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        log = self.logger.bind(op=op_name, model=model)

        def _wait(state: RetryCallState) -> float:
            exc = state.outcome.exception() if state.outcome else None
            if exc is not None:
                hinted = _extract_retry_after(exc)
                if hinted is not None:
                    return min(hinted, RETRY_AFTER_CAP)
            return wait_exponential(multiplier=1, min=RETRY_WAIT_MIN, max=RETRY_WAIT_MAX)(state)

        def _log_retry(state: RetryCallState) -> None:
            exc = state.outcome.exception() if state.outcome else None
            log.warning(
                "ai_call_retry",
                attempt=state.attempt_number,
                error_type=type(exc).__name__ if exc else None,
                status_code=_extract_status_code(exc) if exc else None,
                retry_after_s=_extract_retry_after(exc) if exc else None,
                error_msg=(str(exc)[:200] if exc else None),
            )

        last_exc: BaseException | None = None
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(RETRY_ATTEMPTS),
                wait=_wait,
                retry=retry_if_exception(_is_retryable),
                before_sleep=_log_retry,
                reraise=True,
            ):
                with attempt:
                    start = time.monotonic()
                    log.info("ai_call_start", attempt=attempt.retry_state.attempt_number)
                    try:
                        response = await self._client.aio.models.generate_content(
                            model=model,
                            contents=contents,
                            config=config,
                        )
                    except Exception as exc:
                        last_exc = exc
                        raise
                    latency = time.monotonic() - start
                    usage = getattr(response, "usage_metadata", None)
                    log.info(
                        "ai_call_ok",
                        attempt=attempt.retry_state.attempt_number,
                        latency_s=round(latency, 3),
                        tokens_in=(
                            getattr(usage, "prompt_token_count", None)
                            if usage is not None
                            else None
                        ),
                        tokens_out=(
                            getattr(usage, "candidates_token_count", None)
                            if usage is not None
                            else None
                        ),
                    )
                    return response
        except Exception as exc:
            log.error(
                "ai_call_failed",
                error_type=type(exc).__name__,
                status_code=_extract_status_code(exc),
                error=str(exc)[:200],
            )
            raise AIClientError(f"Gemini {op_name} failed: {exc}") from exc

        # AsyncRetrying always either returns inside the loop or raises.
        raise AIClientError(  # pragma: no cover
            f"Gemini {op_name} produced no response (last_exc={last_exc!r})"
        )
