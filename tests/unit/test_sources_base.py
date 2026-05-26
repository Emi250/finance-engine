"""Unit tests for the AbstractSource runtime (retry / cache / rate-limit / HTTP)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx
from src.config import settings
from src.sources.base import AbstractSource, SourceConfig, SourceError


class _DummySource(AbstractSource):
    """Plain subclass — AbstractSource is abstract only by convention."""


@pytest.fixture
def cache_dir(tmp_path, monkeypatch) -> Iterator[Any]:
    """Point the global settings.cache_dir at a tmp dir, restore after."""
    monkeypatch.setattr(settings, "cache_dir", str(tmp_path))
    yield tmp_path


@pytest.fixture
def source(cache_dir) -> Iterator[_DummySource]:
    src = _DummySource(
        SourceConfig(
            name="dummy",
            base_url="https://api.example.com",
            default_cache_ttl_seconds=60,
            rate_limit_per_second=10000.0,  # effectively disabled
            timeout_seconds=5.0,
            retry_attempts=3,
            retry_min_wait=0.01,
            retry_max_wait=0.05,
        )
    )
    yield src
    src.close()


# ===== Happy path =====


@respx.mock
async def test_fetch_json_returns_parsed_body(source: _DummySource) -> None:
    respx.get("https://api.example.com/things").mock(
        return_value=httpx.Response(200, json={"ok": True, "n": 1})
    )
    async with source.client() as client:
        data = await source.fetch_json(client, "/things", cache=False)
    assert data == {"ok": True, "n": 1}


@respx.mock
async def test_fetch_json_passes_params(source: _DummySource) -> None:
    route = respx.get("https://api.example.com/things").mock(
        return_value=httpx.Response(200, json={})
    )
    async with source.client() as client:
        await source.fetch_json(client, "/things", params={"a": "1", "b": "x"}, cache=False)
    req = route.calls[0].request
    assert req.url.params["a"] == "1"
    assert req.url.params["b"] == "x"


# ===== Retry =====


@respx.mock
async def test_retries_on_5xx_then_succeeds(source: _DummySource) -> None:
    route = respx.get("https://api.example.com/things").mock(
        side_effect=[
            httpx.Response(500),
            httpx.Response(503),
            httpx.Response(200, json={"ok": True}),
        ]
    )
    async with source.client() as client:
        data = await source.fetch_json(client, "/things", cache=False)
    assert data == {"ok": True}
    assert route.call_count == 3


@respx.mock
async def test_retries_on_transport_error(source: _DummySource) -> None:
    route = respx.get("https://api.example.com/things").mock(
        side_effect=[
            httpx.ConnectError("boom"),
            httpx.Response(200, json={"ok": True}),
        ]
    )
    async with source.client() as client:
        data = await source.fetch_json(client, "/things", cache=False)
    assert data == {"ok": True}
    assert route.call_count == 2


@respx.mock
async def test_no_retry_on_404(source: _DummySource) -> None:
    route = respx.get("https://api.example.com/missing").mock(return_value=httpx.Response(404))
    async with source.client() as client:
        with pytest.raises(SourceError):
            await source.fetch_json(client, "/missing", cache=False)
    assert route.call_count == 1


@respx.mock
async def test_no_retry_on_401(source: _DummySource) -> None:
    route = respx.get("https://api.example.com/auth").mock(return_value=httpx.Response(401))
    async with source.client() as client:
        with pytest.raises(SourceError):
            await source.fetch_json(client, "/auth", cache=False)
    assert route.call_count == 1


@respx.mock
async def test_exhausts_retries_then_raises(source: _DummySource) -> None:
    route = respx.get("https://api.example.com/down").mock(return_value=httpx.Response(500))
    async with source.client() as client:
        with pytest.raises(SourceError):
            await source.fetch_json(client, "/down", cache=False)
    assert route.call_count == 3  # retry_attempts=3


# ===== Cache =====


@respx.mock
async def test_cache_hit_skips_http(source: _DummySource) -> None:
    route = respx.get("https://api.example.com/things").mock(
        return_value=httpx.Response(200, json={"x": 1})
    )
    async with source.client() as client:
        a = await source.fetch_json(client, "/things")
        b = await source.fetch_json(client, "/things")
    assert a == b == {"x": 1}
    assert route.call_count == 1


@respx.mock
async def test_cache_false_always_hits_http(source: _DummySource) -> None:
    route = respx.get("https://api.example.com/things").mock(
        return_value=httpx.Response(200, json={"x": 1})
    )
    async with source.client() as client:
        await source.fetch_json(client, "/things", cache=False)
        await source.fetch_json(client, "/things", cache=False)
    assert route.call_count == 2


@respx.mock
async def test_different_params_use_different_cache_keys(source: _DummySource) -> None:
    route = respx.get("https://api.example.com/things").mock(
        return_value=httpx.Response(200, json={"x": 1})
    )
    async with source.client() as client:
        await source.fetch_json(client, "/things", params={"a": "1"})
        await source.fetch_json(client, "/things", params={"a": "2"})
    assert route.call_count == 2


# ===== Rate limiting =====


async def test_rate_limiter_serializes_calls(cache_dir) -> None:
    """With 2 calls/sec → second concurrent call waits ~500ms behind the first."""
    src = _DummySource(
        SourceConfig(
            name="ratelimited",
            base_url="https://api.example.com",
            rate_limit_per_second=2.0,
            retry_min_wait=0.01,
            retry_max_wait=0.05,
        )
    )
    try:
        with respx.mock:
            respx.get("https://api.example.com/x").mock(return_value=httpx.Response(200, json={}))
            async with src.client() as client:
                t0 = time.monotonic()
                await asyncio.gather(
                    src.fetch_json(client, "/x", params={"i": 1}, cache=False),
                    src.fetch_json(client, "/x", params={"i": 2}, cache=False),
                )
                elapsed = time.monotonic() - t0
        # 2 calls / 2 per sec → at least one ~500ms gap
        assert elapsed >= 0.4, f"expected ≥0.4s, got {elapsed:.3f}s"
    finally:
        src.close()
