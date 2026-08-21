"""Async client for a running Ollama instance.

Design notes
------------
* generate / chat return the full answer; generate_stream / chat_stream
  are async iterators that yield partial chunks via httpx streaming, so
  tokens flow as Ollama produces them.
* keep_alive is a *top-level* request field (Ollama ignores it inside
  options); extra generation options are keyword arguments using
  Ollama's own names (num_predict, top_k, top_p, ...).
* Retries cover transport-level failures only, with capped exponential
  backoff plus real jitter. API-level errors raise immediately.
* embed() wraps /api/embed — the retrieval half of the RAG pipeline.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from typing import Any, AsyncIterator, Sequence

import httpx
from typing_extensions import Self

from app.core.exceptions import LLMError

from .config import LocalLLMConfig

logger = logging.getLogger(__name__)

Message = dict[str, str]  # {"role": ..., "content": ...}


class LocalLLMService:
    """Talk to Ollama's /api/generate, /api/chat and /api/embed."""

    def __init__(
        self,
        config: LocalLLMConfig | None = None,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or LocalLLMConfig()
        self._client = client or httpx.AsyncClient(
            base_url=self.config.base_url,
            timeout=httpx.Timeout(
                connect=self.config.connect_timeout,
                read=self.config.timeout,
                write=10.0,
                pool=10.0,
            ),
        )

    # -- lifecycle -----------------------------------------------------

    async def is_ready(self) -> bool:
        """Ping Ollama. Deliberately not cached — health can change."""
        try:
            response = await self._client.get(
                "/api/tags", timeout=self.config.connect_timeout
            )
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    # -- generation ------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        **options: Any,
    ) -> str:
        """Generate a complete response (blocking, non-streaming)."""
        payload = self._payload({"prompt": prompt}, system=system, options=options)
        data = await self._post_json("/api/generate", payload)
        return data.get("response", "")

    async def generate_stream(
        self,
        prompt: str,
        *,
        system: str | None = None,
        **options: Any,
    ) -> AsyncIterator[str]:
        """Yield response tokens as Ollama produces them."""
        payload = self._payload({"prompt": prompt}, system=system, options=options)
        async for chunk in self._stream("/api/generate", payload):
            if text := chunk.get("response"):
                yield text

    # -- chat -------------------------------------------------------------

    async def chat(self, messages: Sequence[Message], **options: Any) -> str:
        """Chat completion over a message history (blocking)."""
        payload = self._payload({"messages": list(messages)}, options=options)
        data = await self._post_json("/api/chat", payload)
        return data.get("message", {}).get("content", "")

    async def chat_stream(
        self, messages: Sequence[Message], **options: Any
    ) -> AsyncIterator[str]:
        """Yield chat tokens as they arrive (message.content chunks)."""
        payload = self._payload({"messages": list(messages)}, options=options)
        async for chunk in self._stream("/api/chat", payload):
            if text := chunk.get("message", {}).get("content"):
                yield text

    # -- retrieval (RAG) ------------------------------------------------------

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts via /api/embed — the retrieval half of RAG."""
        payload = {"model": self.config.model, "input": list(texts)}
        data = await self._post_json("/api/embed", payload)
        return data.get("embeddings", [])

    # -- housekeeping ------------------------------------------------------

    async def list_models(self) -> list[dict[str, Any]]:
        """List locally available models (GET /api/tags)."""
        response = await self._request("GET", "/api/tags")
        return response.json().get("models", [])

    async def pull_model(self, name: str) -> None:
        """Pull a model; stream=False makes Ollama block until done."""
        await self._post_json("/api/pull", {"name": name, "stream": False})

    # -- internals ------------------------------------------------------

    def _payload(
        self,
        body: dict[str, Any],
        *,
        system: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a /api/generate or /api/chat request body."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "stream": False,  # _stream() flips this
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
                **(options or {}),
            },
            "keep_alive": self.config.keep_alive,  # top-level field
            **body,
        }
        if system:
            payload["system"] = system
        return payload

    async def _post_json(
        self, endpoint: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        response = await self._request("POST", endpoint, json=payload)
        return response.json()

    async def _request(
        self,
        method: str,
        endpoint: str,
        *,
        json: dict[str, Any] | None = None,
    ) -> httpx.Response:
        """Issue a request; retry transport failures with capped backoff."""
        last_error: httpx.HTTPError | None = None
        attempts = self.config.max_retries + 1

        for attempt in range(attempts):
            try:
                response = await self._client.request(method, endpoint, json=json)
            except httpx.TransportError as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    delay = min(0.1 * 2**attempt, 5.0) + random.uniform(0.0, 0.1)
                    logger.warning(
                        "Ollama %s %s failed (%d/%d): %s — retrying in %.2fs",
                        method,
                        endpoint,
                        attempt + 1,
                        attempts,
                        exc,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise LLMError(
                    f"Ollama unreachable after {attempts} attempts: {last_error}"
                ) from last_error

            if response.status_code >= 400:
                raise LLMError(
                    f"Ollama API error {response.status_code} on {endpoint}: "
                    f"{response.text}"
                )
            return response

        raise LLMError("Unreachable")  # pragma: no cover

    async def _stream(
        self, endpoint: str, payload: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield NDJSON chunks from a streaming endpoint.

        Uses client.stream() so the body is consumed incrementally — a
        plain post() would buffer the whole answer first. The read
        timeout is disabled: gaps between tokens can be long on CPU.
        """
        timeout = httpx.Timeout(
            connect=self.config.connect_timeout, read=None, write=10.0, pool=10.0
        )
        async with self._client.stream(
            "POST", endpoint, json={**payload, "stream": True}, timeout=timeout
        ) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise LLMError(
                    f"Ollama API error {response.status_code} on {endpoint}: "
                    f"{body.decode(errors='replace')}"
                )
            async for line in response.aiter_lines():
                line = line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("Skipping malformed NDJSON line: %.80s", line)
                    continue
                if "error" in chunk:
                    raise LLMError(f"Ollama stream error: {chunk['error']}")
                yield chunk
