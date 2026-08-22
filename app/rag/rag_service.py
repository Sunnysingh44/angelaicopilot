# app/rag/service.py
"""Thin retrieval facade for the Angel Investor Copilot.

Wraps the Task 018 Retriever with dependency-injected collaborators so the
rest of the application talks to a single retrieval entry point.

Design notes
------------
- One vector-store client: the QdrantVectorStore is constructed once by the
  caller (composition root) and injected; this module never builds its own,
  so there is exactly one live Qdrant connection per process.
- Pass-through results: retrieval returns the chunk dicts produced by the
  Retriever untouched. The vector-store payload is already canonical
  (chunk_id and document_checksum always; content / chunk_index when
  present; filename / document_type / section / page when present), so no
  metadata is re-mapped or duplicated here -- and a partial payload can
  never raise a KeyError.
- Lifecycle: usable as a context manager; close() releases the underlying
  Qdrant connection.

This layer only retrieves evidence. Answer generation, investment scoring
and agent orchestration belong to later tasks and stay out.
"""

from __future__ import annotations

from typing import Any

from app.embeddings.service import EmbeddingService
from app.rag.retriever import Retriever
from app.rag.vector_store import QdrantVectorStore


class RAGService:
    """Service for handling RAG retrieval operations."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedding_service: EmbeddingService,
    ) -> None:
        """
        Initialize the RAG service.

        Args:
            vector_store: An already-constructed vector store. Injected so
                the caller controls the single Qdrant client.
            embedding_service: The existing service for creating query
                embeddings.
        """
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.retriever = Retriever(
            vector_store=vector_store,
            embedding_service=embedding_service,
        )

    def retrieve_context(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """
        Retrieve relevant context for a query.

        Args:
            query: Natural language query.
            limit: Maximum number of results to return.

        Returns:
            Retrieved chunks with their metadata, ordered by relevance.
            The dicts are the Retriever's own results, passed through
            untouched.
        """
        return self._retrieve(query, limit=limit)

    def retrieve_with_filters(
        self, query: str, filters: dict[str, Any], limit: int = 10
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant context for a query with filters.

        Args:
            query: Natural language query.
            filters: Filters to apply to the search.
            limit: Maximum number of results to return.

        Returns:
            Retrieved chunks with their metadata, ordered by relevance.
        """
        return self._retrieve(query, limit=limit, filter_payload=filters)

    def _retrieve(
        self,
        query: str,
        *,
        limit: int,
        filter_payload: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Single delegation point; results pass through untouched."""
        return self.retriever.retrieve(
            query, limit=limit, filter_payload=filter_payload
        )

    def close(self) -> None:
        """Close the vector store connection."""
        self.vector_store.close()

    def __enter__(self) -> RAGService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
