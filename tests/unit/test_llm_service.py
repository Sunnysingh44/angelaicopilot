"""Unit tests for the Ollama integration — no live server required.

Runs against httpx.MockTransport, so it is hermetic: no Ollama, no
network, no environment mutation.

    pytest tests/test_llm_service.py -v
"""

from __future__ import annotations

import json
from typing import Any, Callable

import httpx
import pytest

from app.core.exceptions import LLMError
from app.llm import LLMSettings, LocalLLMConfig, LocalLLMService


def make_service(
    handler: Callable[[httpx.Request], httpx.Response],
    config: LocalLLMConfig | None = None,
) -> LocalLLMService:
    """Build a service wired to an in-memory transport."""
    config = config or LocalLLMConfig(base_url="http://ollama.test")
    client = httpx.AsyncClient(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    )
    return LocalLLMService(config, client=client)


def test_config_defaults_and_validation() -> None:
    config = LocalLLMConfig()
    assert config.model == "llama3.2"
    assert config.keep_alive == "5m"

    with pytest.raises(ValueError, match="temperature"):
        LocalLLMConfig(temperature=2.5)
    with pytest.raises(ValueError, match="timeout"):
        LocalLLMConfig(timeout=0)
    with pytest.raises(ValueError, match="max_tokens"):
        LocalLLMConfig(max_tokens=0)
    with pytest.raises(ValueError, match="base_url"):
        LocalLLMConfig(base_url="   ")


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "mistral")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "30.0")

    config = LLMSettings.from_env().to_config()
    assert config.model == "mistral"
    assert config.timeout == 30.0

    monkeypatch.setenv("OLLAMA_TIMEOUT", "soon")
    with pytest.raises(ValueError, match="float"):
        LLMSettings.from_env()


@pytest.mark.asyncio
async def test_generate_posts_expected_payload() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"response": "hello"})

    service = make_service(handler)
    out = await service.generate("hi", system="be brief", num_predict=64)

    assert out == "hello"
    assert seen["model"] == "llama3.2"
    assert seen["stream"] is False
    assert seen["keep_alive"] == "5m"  # top level…
    assert "keep_alive" not in seen["options"]  # …not in options
    assert seen["options"]["num_predict"] == 64  # kwarg override wins
    assert seen["options"]["temperature"] == 0.7
    assert seen["system"] == "be brief"


@pytest.mark.asyncio
async def test_chat_stream_yields_message_content_chunks() -> None:
    lines = [
        {"message": {"role": "assistant", "content": "Hel"}},
        {"message": {"role": "assistant", "content": "lo"}},
        {"message": {"role": "assistant", "content": ""}, "done": True},
    ]
    body = "\n".join(json.dumps(line) for line in lines)

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, text=body)

    service = make_service(handler)
    chunks = [c async for c in service.chat_stream([{"role": "user", "content": "hi"}])]
    assert chunks == ["Hel", "lo"]


@pytest.mark.asyncio
async def test_stream_error_raises_llm_error() -> None:
    body = json.dumps({"error": "model 'nope' not found"})
    service = make_service(lambda r: httpx.Response(200, text=body))

    with pytest.raises(LLMError, match="not found"):
        async for _ in service.generate_stream("hi"):
            pass


@pytest.mark.asyncio
async def test_api_error_maps_to_llm_error() -> None:
    service = make_service(lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(LLMError, match="500"):
        await service.generate("hi")


@pytest.mark.asyncio
async def test_embed_returns_vector_matrix() -> None:
    service = make_service(
        lambda r: httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
    )
    vectors = await service.embed(["a", "b"])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]


@pytest.mark.asyncio
async def test_retries_on_transport_error() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json={"response": "ok"})

    config = LocalLLMConfig(base_url="http://ollama.test", max_retries=1)
    service = make_service(handler, config)

    assert await service.generate("hi") == "ok"
    assert calls["n"] == 2
