"""Local embedding service backed by a running Ollama instance.

Chunks are embedded through the batched POST /api/embed endpoint
(Ollama >= 0.1.44). If the server predates that endpoint, the service
detects the 404 once and transparently falls back to the legacy
single-prompt POST /api/embeddings route.

Improvements over the previous implementation:

* Batching    - ceil(n / batch_size) round-trips instead of n.
* Keep-alive  - a requests.Session pools the TCP connection.
* Resilience  - jittered exponential backoff on connection errors and
                5xx responses; 4xx fails fast with the server message.
* Validation  - rejects non-numeric, non-finite and empty vectors and
                returns a defensive float copy instead of an alias.
* Diagnostics - every failure is wrapped once, chained with
                'raise ... from e', and keeps the HTTP status/body.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, replace
from typing import Any, Sequence

import requests

from app.core.exceptions import EmbeddingError
from app.rag.chunking import Chunk

logger = logging.getLogger(__name__)

Vector = list[float]
_JSON_NUMBER = (int, float)
_LEGACY_STATUSES = frozenset({404, 405})


class _LegacyEndpoint(Exception):
    """Internal: the server does not expose the batch endpoint."""


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """A chunk embedding with its identity preserved."""

    chunk_id: str
    document_checksum: str
    embedding: Vector


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Tunables for EmbeddingService, validated at construction time."""

    base_url: str = "http://localhost:11434"
    model: str = "nomic-embed-text"
    timeout: float = 60.0  # read timeout, seconds
    connect_timeout: float = 5.0  # connect timeout, seconds
    batch_size: int = 32  # texts per /api/embed call
    max_retries: int = 3  # retries per request on transient failure
    backoff_base: float = 0.4  # first backoff delay, seconds

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url must not be blank")
        if self.timeout <= 0 or self.connect_timeout <= 0:
            raise ValueError("timeouts must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")


class EmbeddingService:
    """Embeds document chunks through a local Ollama server."""

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        *,
        session: requests.Session | None = None,
        **overrides: Any,
    ) -> None:
        if config is not None and overrides:
            config = replace(config, **overrides)
        self.config = config or EmbeddingConfig(**overrides)
        self._session = session or requests.Session()
        self._batch_supported: bool | None = None  # None = not probed yet

    # -- compatibility properties (older call sites read these) ---------

    @property
    def base_url(self) -> str:
        return self.config.base_url

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def timeout(self) -> float:
        return self.config.timeout

    # -- public API ------------------------------------------------------

    def embed_chunk(self, chunk: Chunk) -> EmbeddingResult:
        """Embed a single chunk, preserving its identity fields."""
        self._require_content(chunk)
        vector = self._embed_texts([chunk.content])[0]
        return EmbeddingResult(chunk.chunk_id, chunk.document_checksum, vector)

    def embed_chunks(self, chunks: Sequence[Chunk]) -> list[EmbeddingResult]:
        """Embed chunks in as few round-trips as possible, in input order."""
        chunks = list(chunks)
        if not chunks:
            return []
        for chunk in chunks:
            self._require_content(chunk)

        vectors = self._embed_texts([c.content for c in chunks])
        if len(vectors) != len(chunks):
            raise EmbeddingError(
                f"Ollama returned {len(vectors)} embeddings for {len(chunks)} chunks"
            )
        return [
            EmbeddingResult(c.chunk_id, c.document_checksum, v)
            for c, v in zip(chunks, vectors)
        ]

    # -- transport -------------------------------------------------------

    def _embed_texts(self, texts: list[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start : start + self.config.batch_size]
            if self._batch_supported is False:
                vectors.extend(self._embed_one(text) for text in batch)
                continue
            try:
                vectors.extend(self._embed_batch(batch))
                self._batch_supported = True
            except _LegacyEndpoint:
                logger.info("server lacks /api/embed; using /api/embeddings")
                self._batch_supported = False
                vectors.extend(self._embed_one(text) for text in batch)
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[Vector]:
        body = self._post("/api/embed", {"model": self.config.model, "input": batch})
        raw = body.get("embeddings")
        if not isinstance(raw, list):
            raise EmbeddingError(
                "Invalid embedding response: 'embeddings' is not a list"
            )
        if len(raw) != len(batch):
            raise EmbeddingError(
                f"Ollama returned {len(raw)} embeddings for a batch of {len(batch)}"
            )
        logger.debug("embedded batch of %d via /api/embed", len(batch))
        return [self._validate(vector) for vector in raw]

    def _embed_one(self, text: str) -> Vector:
        body = self._post(
            "/api/embeddings", {"model": self.config.model, "prompt": text}
        )
        return self._validate(body.get("embedding"))

    def _post(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        url = f"{self.config.base_url.rstrip('/')}{path}"
        delays = self._backoff_schedule()
        last: Exception | None = None

        for attempt in range(self.config.max_retries + 1):
            try:
                response = self._session.post(
                    url,
                    json=payload,
                    timeout=(self.config.connect_timeout, self.config.timeout),
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                last = exc  # transient - retried below
            else:
                if path == "/api/embed" and response.status_code in _LEGACY_STATUSES:
                    raise _LegacyEndpoint(path)
                if response.status_code >= 500:
                    last = requests.HTTPError(
                        f"server error {response.status_code}",
                        response=response,
                    )
                elif response.status_code >= 400:
                    raise EmbeddingError(
                        f"Ollama rejected the request to {path} "
                        f"(HTTP {response.status_code}): "
                        f"{response.text[:200]!r}"
                    )
                else:
                    return self._decode(response)

            if attempt < self.config.max_retries:
                delay = next(delays)
                logger.warning(
                    "Ollama request to %s failed (%s); retrying in %.2fs",
                    path,
                    last,
                    delay,
                )
                time.sleep(delay)

        raise EmbeddingError(
            f"Failed to get embedding from Ollama ({path}) after "
            f"{self.config.max_retries + 1} attempts: {last}"
        ) from last

    def _backoff_schedule(self):
        base = self.config.backoff_base
        attempt = 0
        while True:
            yield base * (2**attempt) + random.uniform(0, base / 2)
            attempt += 1

    def _decode(self, response: requests.Response) -> dict[str, object]:
        try:
            body = response.json()
        except ValueError as exc:
            raise EmbeddingError(
                f"Ollama returned a non-JSON body: {response.text[:200]!r}"
            ) from exc
        if not isinstance(body, dict):
            raise EmbeddingError(
                f"Unexpected Ollama response shape: {type(body).__name__}"
            )
        return body

    # -- validation --------------------------------------------------------

    @staticmethod
    def _validate(raw: object) -> Vector:
        if not isinstance(raw, list):
            raise EmbeddingError("Invalid embedding response: embedding is not a list")
        if not raw:
            raise EmbeddingError("Invalid embedding response: embedding is empty")
        for index, value in enumerate(raw):
            # bool is an int subclass in Python - reject it explicitly.
            if isinstance(value, bool) or not isinstance(value, _JSON_NUMBER):
                raise EmbeddingError(
                    "Invalid embedding response: contains non-numeric "
                    f"values (dimension {index}: {value!r})"
                )
            if not math.isfinite(value):
                raise EmbeddingError(
                    "Invalid embedding response: contains non-finite "
                    f"values (dimension {index})"
                )
        # Defensive float copy: callers cannot mutate Ollama's payload
        # and ints are normalised to the Vector dtype.
        return [float(value) for value in raw]

    @staticmethod
    def _require_content(chunk: Chunk) -> None:
        if not (chunk.content and chunk.content.strip()):
            raise EmbeddingError(
                f"Cannot embed empty or whitespace-only chunk ({chunk.chunk_id})"
            )

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Release the pooled connection."""
        self._session.close()

    def __enter__(self) -> EmbeddingService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
