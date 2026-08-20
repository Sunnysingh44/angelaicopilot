"""Unit tests for the Retriever.

Doubles are specced against the VectorStore / QueryEmbedder protocols,
so this module imports neither the Qdrant adapter nor qdrant_client —
pytest collection works even where the client package is absent or
incompatible (e.g. qdrant-client >= 2.0).
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from app.rag.retriever import (
    DEFAULT_RESULT_LIMIT,
    QueryEmbedder,
    Retriever,
    VectorStore,
)

QUERY = "test query"
EMBEDDING = [0.1, 0.2, 0.3, 0.4]

HIT = {
    "chunk_id": "chunk1",
    "content": "test content 1",
    "score": 0.95,
    "document_checksum": "checksum1",
    "filename": "test.txt",
    "chunk_index": 0,
    "document_type": "txt",
    "section": "section1",
    "page": "1",
}


@pytest.fixture()
def vector_store() -> Mock:
    """A protocol-specced double that returns one canned hit.

    Never Mock(spec=QdrantVectorStore): that would import the Qdrant
    adapter — and qdrant_client — during test collection.
    """
    store = Mock(spec=VectorStore)
    store.search.return_value = [HIT]
    return store


@pytest.fixture()
def embedding_service() -> Mock:
    """An embedding-service double with a deterministic vector."""
    service = Mock(spec=QueryEmbedder)
    service.embed_chunks.return_value = [Mock(embedding=EMBEDDING, chunk_id="query")]
    return service


@pytest.fixture()
def retriever(vector_store: Mock, embedding_service: Mock) -> Retriever:
    return Retriever(vector_store=vector_store, embedding_service=embedding_service)


class TestInitialization:
    def test_stores_dependencies(self, retriever, vector_store, embedding_service):
        assert retriever.vector_store is vector_store
        assert retriever.embedding_service is embedding_service


class TestRetrieve:
    def test_returns_hits_from_store(self, retriever, vector_store):
        assert retriever.retrieve(QUERY) == vector_store.search.return_value

    def test_query_is_embedded_once(self, retriever, embedding_service):
        retriever.retrieve(QUERY)
        embedding_service.embed_chunks.assert_called_once()

    def test_embedded_chunk_wraps_query(self, retriever, embedding_service):
        retriever.retrieve(QUERY)
        (chunks,), _ = embedding_service.embed_chunks.call_args
        assert [chunk.content for chunk in chunks] == [QUERY]

    def test_query_chunk_is_fully_specified(self, retriever, embedding_service):
        """The placeholder chunk must satisfy Chunk's required fields."""
        retriever.retrieve(QUERY)
        (chunks,), _ = embedding_service.embed_chunks.call_args
        chunk = chunks[0]
        assert (chunk.start_offset, chunk.end_offset) == (0, len(QUERY))
        assert chunk.chunk_index == 0
        assert chunk.document_checksum == ""

    def test_forwards_search_parameters(self, retriever, vector_store):
        filters = {"document_type": "txt"}

        retriever.retrieve(QUERY, limit=5, score_threshold=0.8, filter_payload=filters)

        vector_store.search.assert_called_once_with(
            query_vector=EMBEDDING,
            limit=5,
            score_threshold=0.8,
            filter_payload=filters,
        )

    def test_default_limit_is_applied(self, retriever, vector_store):
        retriever.retrieve(QUERY)
        kwargs = vector_store.search.call_args.kwargs
        assert kwargs["limit"] == DEFAULT_RESULT_LIMIT

    def test_empty_result_set(self, retriever, vector_store):
        vector_store.search.return_value = []
        assert retriever.retrieve(QUERY) == []


class TestValidation:
    @pytest.mark.parametrize(
        "query", ["", "   ", "\n\t"], ids=["empty", "spaces", "tabs"]
    )
    def test_blank_query_raises(self, retriever, embedding_service, query):
        with pytest.raises(ValueError, match="non-empty"):
            retriever.retrieve(query)
        # Fail fast: no embedding round-trip may happen.
        embedding_service.embed_chunks.assert_not_called()

    @pytest.mark.parametrize("limit", [0, -1], ids=["zero", "negative"])
    def test_non_positive_limit_raises(self, retriever, vector_store, limit):
        with pytest.raises(ValueError, match="limit"):
            retriever.retrieve(QUERY, limit=limit)
        vector_store.search.assert_not_called()

    @pytest.mark.parametrize("threshold", [-0.1, 1.5], ids=["below", "above"])
    def test_score_threshold_out_of_range_raises(self, retriever, threshold):
        with pytest.raises(ValueError, match="score_threshold"):
            retriever.retrieve(QUERY, score_threshold=threshold)


class TestLogging:
    def test_logs_retrieval_summary(self, retriever, caplog):
        with caplog.at_level("INFO", logger="app.rag.retriever"):
            retriever.retrieve(QUERY)

        assert any(
            "Retrieved 1 chunk(s)" in record.message for record in caplog.records
        )
