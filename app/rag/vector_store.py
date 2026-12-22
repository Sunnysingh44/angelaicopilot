"""Qdrant vector store for the Angel Investor Copilot.

Stores document-chunk embeddings in Qdrant together with the provenance
metadata required to trace every vector back to its source document.

Design notes
------------
- Idempotent by construction: point IDs are derived deterministically from
  chunk IDs, so re-ingesting a document upserts in place instead of
  duplicating vectors.
- Safe schema handling: an existing collection is validated, never silently
  dropped. A dimension mismatch is a hard error.
- Batched writes: large ingests are split into fixed-size batches so a
  single oversized payload can never fail a whole document.
- Honest counts: deletion reports how many points were removed by counting
  the checksum filter *before* deleting (Qdrant's delete API does not
  return match counts).
- Search is exposed as the thin ``search()`` pass-through added for the
  retrieval task; relevance interpretation, evidence assembly and answer
  generation stay out of scope for this module.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Sequence

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    ScoredPoint,
    VectorParams,
)

from app.core.exceptions import EmbeddingError
from app.embeddings.service import EmbeddingResult

logger = logging.getLogger(__name__)

# Namespace used to derive stable UUIDv5 point IDs from free-form chunk IDs.
_POINT_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "angel-investor-copilot/chunks")

# Provenance fields copied onto the payload when present on the chunk.
_OPTIONAL_PROVENANCE = ("filename", "document_type", "section", "page")

# Attribute names the chunk position has gone by across EmbeddingResult
# revisions. The payload always exposes it under the canonical
# "chunk_index" key regardless of which attribute carries it.
_CHUNK_INDEX_FIELDS = ("chunk_index", "index", "chunk_number", "position", "sequence")

# Same treatment for the chunk text: the payload always uses the
# canonical "content" key no matter which attribute carries the text.
_CONTENT_FIELDS = ("content", "text", "chunk_text", "content_text", "raw_text", "body")


@dataclass(frozen=True)
class VectorStoreConfig:
    """Configuration for the Qdrant vector store."""

    url: str = "http://localhost:6333"
    api_key: str | None = None
    collection_name: str = "angel_investor_copilot"
    vector_size: int = 768
    batch_size: int = 64
    timeout: float = 30.0
    prefer_grpc: bool = False


class QdrantVectorStore:
    """Qdrant-backed vector store with deterministic, idempotent writes."""

    def __init__(self, config: VectorStoreConfig) -> None:
        self.config = config
        self.client = QdrantClient(
            url=config.url,
            api_key=config.api_key,
            timeout=config.timeout,
            prefer_grpc=config.prefer_grpc,
        )
        self._ensure_collection()

    # -- lifecycle -------------------------------------------------------

    def initialise_collection(self) -> None:
        """Create/validate the collection (idempotent)."""
        self._ensure_collection()

    def close(self) -> None:
        """Release the underlying HTTP/gRPC connection pool."""
        self.client.close()

    def _ensure_collection(self) -> None:
        """Create the collection when missing; validate it when present.

        The previous implementation swallowed *every* exception raised
        inside its try block -- including its own dimension-mismatch error
        -- and then called ``recreate_collection``, silently dropping all
        existing points. Existence is now checked explicitly and a wrong
        vector size is a hard error instead of a data-loss event.
        """
        if not self.client.collection_exists(self.config.collection_name):
            self.client.create_collection(
                collection_name=self.config.collection_name,
                vectors_config=VectorParams(
                    size=self.config.vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Created collection %r", self.config.collection_name)
            return

        info = self.client.get_collection(self.config.collection_name)
        existing = self._vector_size_from(info.config.params.vectors)
        if existing != self.config.vector_size:
            raise EmbeddingError(
                f"Collection '{self.config.collection_name}' exists with "
                f"vector size {existing}, expected {self.config.vector_size}"
            )

    @staticmethod
    def _vector_size_from(vectors: Any) -> int:
        """Read the size from anonymous or named vector configuration."""
        size = getattr(vectors, "size", None)
        if size is None and isinstance(vectors, dict):
            size = next(iter(vectors.values())).size
        return size

    # -- reads -------------------------------------------------------------

    def collection_exists(self) -> bool:
        """Whether the backing collection exists."""
        return self.client.collection_exists(self.config.collection_name)

    def count(self) -> int:
        """Exact number of points in the collection (0 if it is missing)."""
        try:
            return self.client.count(
                collection_name=self.config.collection_name, exact=True
            ).count
        except UnexpectedResponse:
            return 0

    def search(
        self,
        query_vector: Sequence[float],
        limit: int,
        query_filter: Filter | None = None,
        *,
        score_threshold: float | None = None,
        filter_payload: Dict[str, Any] | None = None,
    ) -> list[dict]:
        """Return the nearest points for a query vector, best match first.

        Scores are Qdrant's own (cosine similarity for this collection) and
        each point's payload carries the provenance fields written at ingest
        time. Added for the retrieval task -- see the module docstring.

        Args:
            query_vector: Embedding of the query, config.vector_size long.
            limit: Maximum number of points to return.
            query_filter: Optional Qdrant filter restricting the search.
            score_threshold: Minimum cosine similarity for a returned point.
            filter_payload: Optional payload field equality conditions (the
                Retriever's filter interface), combined with query_filter.
        """
        result = self.client.query_points(
            collection_name=self.config.collection_name,
            query=query_vector,
            query_filter=self._combine_filters(query_filter, filter_payload),
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [self._to_retrieved_chunk(point) for point in result.points]

    @staticmethod
    def _to_retrieved_chunk(point: ScoredPoint) -> dict:
        """Convert a Qdrant point to the Retriever's RetrievedChunk shape."""
        payload = point.payload or {}
        return {
            "chunk_id": str(payload.get("chunk_id", point.id)),
            "content": str(payload.get("content", "")),
            "score": float(point.score),
            "document_checksum": str(payload.get("document_checksum", "")),
            "filename": str(payload.get("filename", "")),
            "chunk_index": int(payload.get("chunk_index", 0)),
            "document_type": str(payload.get("document_type", "")),
            "section": str(payload.get("section", "")),
            "page": str(payload.get("page", "")),
        }

    @staticmethod
    def _combine_filters(
        query_filter: Filter | None,
        filter_payload: Dict[str, Any] | None,
    ) -> Filter | None:
        """Merge the Qdrant filter with payload equality conditions."""
        if not filter_payload:
            return query_filter
        conditions = [
            FieldCondition(key=str(key), match=MatchValue(value=value))
            for key, value in filter_payload.items()
        ]
        if query_filter is None:
            return Filter(must=conditions)
        return Filter(must=[query_filter, *conditions])

    # -- writes ------------------------------------------------------------

    def upsert(self, embedded_chunks: Sequence[EmbeddingResult]) -> int:
        """Upsert embedded chunks, returning the number of points written.

        Points are written in batches of ``config.batch_size`` so a very
        large document cannot exceed request-size limits.

        Raises:
            EmbeddingError: If any chunk is missing required data or its
                vector has the wrong dimensionality.
        """
        if not embedded_chunks:
            return 0

        points = [self._to_point(chunk) for chunk in embedded_chunks]

        batch_size = self.config.batch_size
        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.config.collection_name,
                points=points[start : start + batch_size],
                wait=True,
            )

        logger.info(
            "Upserted %d points into %r", len(points), self.config.collection_name
        )
        return len(points)

    def delete_document(self, document_checksum: str) -> int:
        """Delete every vector belonging to ``document_checksum``.

        Returns the number of points removed. Qdrant's delete API does not
        report a match count, so the matching set is counted first.

        Raises:
            EmbeddingError: If ``document_checksum`` is empty.
        """
        if not document_checksum:
            raise EmbeddingError("Document checksum is required for deletion")

        checksum_filter = Filter(
            must=[
                FieldCondition(
                    key="document_checksum",
                    match=MatchValue(value=document_checksum),
                )
            ]
        )

        deleted = self.client.count(
            collection_name=self.config.collection_name,
            count_filter=checksum_filter,
            exact=True,
        ).count

        if deleted:
            self.client.delete(
                collection_name=self.config.collection_name,
                points_selector=FilterSelector(filter=checksum_filter),
                wait=True,
            )
            logger.info("Deleted %d points for checksum %s", deleted, document_checksum)
        return deleted

    # -- internals -----------------------------------------------------------

    def _to_point(self, chunk: EmbeddingResult) -> PointStruct:
        self._validate(chunk)
        return PointStruct(
            id=self._point_id(chunk.chunk_id),
            vector=list(chunk.embedding),
            payload=self._payload_for(chunk),
        )

    def _validate(self, chunk: EmbeddingResult) -> None:
        if not chunk.chunk_id:
            raise EmbeddingError("Chunk ID is required for upsert")
        if not chunk.document_checksum:
            raise EmbeddingError("Document checksum is required for upsert")
        if not chunk.embedding:
            raise EmbeddingError("Vector embedding is required for upsert")
        if len(chunk.embedding) != self.config.vector_size:
            raise EmbeddingError(
                f"Vector dimension mismatch: expected {self.config.vector_size}, "
                f"got {len(chunk.embedding)} for chunk {chunk.chunk_id}"
            )

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        """Map a chunk ID onto a Qdrant-legal point ID.

        Qdrant only accepts UUIDs or unsigned integers as point IDs.
        Chunk IDs that already parse as UUIDs pass through normalised;
        anything else is mapped through UUIDv5 so the mapping stays
        deterministic and idempotent across ingest runs.
        """
        try:
            return str(uuid.UUID(chunk_id))
        except (ValueError, AttributeError, TypeError):
            return str(uuid.uuid5(_POINT_ID_NAMESPACE, chunk_id))

    @staticmethod
    def _payload_for(chunk: EmbeddingResult) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "chunk_id": chunk.chunk_id,
            "document_checksum": chunk.document_checksum,
        }
        content = QdrantVectorStore._content_of(chunk)
        if content is not None:
            payload["content"] = content
        chunk_index = QdrantVectorStore._chunk_index_of(chunk)
        if chunk_index is not None:
            payload["chunk_index"] = chunk_index
        for field in _OPTIONAL_PROVENANCE:
            value = getattr(chunk, field, None)
            if value is not None:
                payload[field] = value
        return payload

    @staticmethod
    def _chunk_index_of(chunk: EmbeddingResult) -> int | None:
        """Read the chunk position, tolerating the attribute names the
        embedding service has used across revisions."""
        for name in _CHUNK_INDEX_FIELDS:
            value = getattr(chunk, name, None)
            if isinstance(value, int):
                return value
        return None

    @staticmethod
    def _content_of(chunk: EmbeddingResult) -> str | None:
        """Read the chunk text, tolerating the attribute names the
        embedding service has used across revisions."""
        for name in _CONTENT_FIELDS:
            value = getattr(chunk, name, None)
            if isinstance(value, str):
                return value
        return None
