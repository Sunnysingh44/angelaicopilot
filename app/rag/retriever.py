"""Retriever implementation for the RAG system.

Embeds a natural-language query, runs a k-NN search against the
vector store and returns typed hits ordered by similarity — failing
fast on inputs that could never produce useful results.

Only depends on the pure ``app.rag.chunking`` module: the concrete
Qdrant adapter and embedding service are referenced through the
VectorStore / QueryEmbedder protocols below, so importing this
module never pulls qdrant_client into the process.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Protocol, Sequence, TypedDict

from app.rag.chunking import Chunk

__all__ = [
    "Retriever",
    "RetrievedChunk",
    "VectorStore",
    "QueryEmbedder",
    "DEFAULT_RESULT_LIMIT",
]

logger = logging.getLogger(__name__)

DEFAULT_RESULT_LIMIT = 10
_QUERY_CHUNK_ID = "query"


class RetrievedChunk(TypedDict):
    """Documented shape of a single search hit."""

    chunk_id: str
    content: str
    score: float
    document_checksum: str
    filename: str
    chunk_index: int
    document_type: str
    section: str
    page: str


class VectorStore(Protocol):
    """The slice of vector-store API the retriever relies on."""

    def search(
        self,
        *,
        query_vector: Sequence[float],
        limit: int,
        score_threshold: float | None = None,
        filter_payload: Mapping[str, Any] | None = None,
    ) -> list[RetrievedChunk]: ...


class QueryEmbedder(Protocol):
    """The slice of embedding API the retriever relies on."""

    def embed_chunks(self, chunks: Sequence[Chunk]) -> Sequence[Chunk]: ...


class Retriever:
    """Finds the chunks most relevant to a query via k-NN search."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: QueryEmbedder,
    ) -> None:
        """Bind the retriever to a vector store and an embedding service.

        QdrantVectorStore and EmbeddingService satisfy these protocols
        structurally — no adapter code required.
        """
        self.vector_store = vector_store
        self.embedding_service = embedding_service

    def retrieve(
        self,
        query: str,
        limit: int = DEFAULT_RESULT_LIMIT,
        score_threshold: float | None = None,
        filter_payload: Mapping[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the chunks most relevant to ``query``.

        Args:
            query: Natural-language search query (must be non-empty).
            limit: Maximum number of hits to return (>= 1).
            score_threshold: Minimum similarity score in [0, 1], or
                None to keep every hit the store returns.
            filter_payload: Optional Qdrant payload filters.

        Returns:
            Search hits ordered by descending similarity.

        Raises:
            ValueError: If ``query`` is blank, ``limit`` < 1, or
                ``score_threshold`` lies outside [0, 1].
        """
        self._validate(query, limit, score_threshold)
        query_vector = self._embed_query(query)

        logger.debug(
            "Searching vector store (limit=%d, threshold=%s, filters=%s)",
            limit,
            score_threshold,
            bool(filter_payload),
        )
        results = self.vector_store.search(
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            filter_payload=filter_payload,
        )

        logger.info("Retrieved %d chunk(s) for %d-char query", len(results), len(query))
        return results

    def _embed_query(self, query: str) -> list[float]:
        """Embed a single query via the shared chunk-embedding endpoint.

        A query is not a document chunk, so the provenance fields
        carry honest placeholders: no checksum, chunk 0, and offsets
        spanning the entire query text.
        """
        placeholder = Chunk(
            content=query,
            chunk_id=_QUERY_CHUNK_ID,
            document_checksum="",
            chunk_index=0,
            start_offset=0,
            end_offset=len(query),
        )
        [embedded] = self.embedding_service.embed_chunks([placeholder])
        # Copy, so callers can never mutate the service's internals.
        return list(embedded.embedding)

    @staticmethod
    def _validate(query: str, limit: int, score_threshold: float | None) -> None:
        """Fail fast — before any embedding or network round-trip."""
        if not query.strip():
            raise ValueError("query must be a non-empty string")
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if score_threshold is not None and not 0.0 <= score_threshold <= 1.0:
            raise ValueError(
                f"score_threshold must be in [0, 1], got {score_threshold}"
            )
