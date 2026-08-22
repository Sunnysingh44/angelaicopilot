# tests/unit/test_rag_service.py
"""Unit tests for the RAG Service.

Covers the thin retrieval facade that wires the Task 018 Retriever to an
injected vector store and embedding service. Everything is mocked, so the
suite needs neither Ollama nor a running Qdrant instance.
"""

from unittest.mock import Mock, patch

import pytest

from app.embeddings.service import EmbeddingService
from app.rag.rag_service import RAGService
from app.rag.vector_store import QdrantVectorStore


@pytest.fixture()
def vector_store() -> Mock:
    """Injected vector-store stub -- no live Qdrant client."""
    return Mock(spec=QdrantVectorStore)


@pytest.fixture()
def embedding_service() -> Mock:
    """Injected embedding-service stub -- no live Ollama model."""
    return Mock(spec=EmbeddingService)


def _chunk(chunk_id: str, **overrides) -> dict:
    """Build a chunk dict shaped like the real vector-store payload.

    chunk_id and document_checksum are unconditional; content / chunk_index
    are canonical when present; provenance fields appear only when present.
    """
    chunk = {
        "chunk_id": chunk_id,
        "document_checksum": f"checksum-{chunk_id}",
        "content": f"content of {chunk_id}",
        "chunk_index": 0,
        "score": 0.9,
    }
    chunk.update(overrides)
    return chunk


class TestRAGServiceInitialization:
    def test_initializes_with_injected_dependencies(
        self, vector_store, embedding_service
    ):
        """RAGService stores the injected collaborators and builds a Retriever."""
        service = RAGService(
            vector_store=vector_store, embedding_service=embedding_service
        )

        assert service.vector_store is vector_store
        assert service.embedding_service is embedding_service
        assert service.retriever is not None

    def test_creates_retriever_with_correct_dependencies(
        self, vector_store, embedding_service
    ):
        """The Retriever is constructed with the injected collaborators."""
        with patch("app.rag.rag_service.Retriever") as mock_retriever_class:
            service = RAGService(
                vector_store=vector_store, embedding_service=embedding_service
            )

            mock_retriever_class.assert_called_once_with(
                vector_store=vector_store,
                embedding_service=embedding_service,
            )
            assert service.retriever is mock_retriever_class.return_value


class TestRAGServiceRetrieveContext:
    def test_retrieve_context_passes_results_through(
        self, vector_store, embedding_service
    ):
        """Retriever results come back untouched, including partial metadata."""
        chunks = [
            _chunk(
                "chunk1",
                score=0.95,
                filename="pitch_deck.pdf",
                document_type="pdf",
                section="Financials",
                page=3,
                content="Revenue grew 40% year over year.",
            ),
            # No section / page / filename -- incomplete metadata must not
            # crash retrieval (spec test #13).
            _chunk("chunk2", score=0.85, chunk_index=1),
        ]
        mock_retriever = Mock()
        mock_retriever.retrieve.return_value = chunks

        with patch("app.rag.rag_service.Retriever", return_value=mock_retriever):
            service = RAGService(
                vector_store=vector_store, embedding_service=embedding_service
            )

            result = service.retrieve_context("what is the runway?", limit=5)

        assert result == chunks
        assert [c["chunk_id"] for c in result] == ["chunk1", "chunk2"]
        assert result[0]["score"] == 0.95
        assert result[0]["document_checksum"] == "checksum-chunk1"
        assert result[0]["filename"] == "pitch_deck.pdf"
        assert result[0]["section"] == "Financials"
        assert result[0]["page"] == 3
        assert "section" not in result[1]

    def test_retrieve_context_calls_retriever_with_correct_parameters(
        self, vector_store, embedding_service
    ):
        """Query, limit and the empty filter reach the Retriever unchanged."""
        mock_retriever = Mock()
        mock_retriever.retrieve.return_value = []

        with patch("app.rag.rag_service.Retriever", return_value=mock_retriever):
            service = RAGService(
                vector_store=vector_store, embedding_service=embedding_service
            )

            service.retrieve_context("test query", limit=10)

            mock_retriever.retrieve.assert_called_once_with(
                "test query", limit=10, filter_payload=None
            )

    def test_retrieve_context_default_limit(self, vector_store, embedding_service):
        """The default limit is 10 when not specified."""
        mock_retriever = Mock()
        mock_retriever.retrieve.return_value = []

        with patch("app.rag.rag_service.Retriever", return_value=mock_retriever):
            service = RAGService(
                vector_store=vector_store, embedding_service=embedding_service
            )

            service.retrieve_context("test query")

            mock_retriever.retrieve.assert_called_once_with(
                "test query", limit=10, filter_payload=None
            )


class TestRAGServiceRetrieveWithFilters:
    def test_retrieve_with_filters_passes_results_through(
        self, vector_store, embedding_service
    ):
        """Filtered retrieval also passes results through untouched."""
        chunks = [_chunk("chunk1", score=0.95, document_type="txt")]
        mock_retriever = Mock()
        mock_retriever.retrieve.return_value = chunks

        with patch("app.rag.rag_service.Retriever", return_value=mock_retriever):
            service = RAGService(
                vector_store=vector_store, embedding_service=embedding_service
            )

            result = service.retrieve_with_filters(
                "test query", {"document_type": "txt"}, limit=5
            )

        assert result == chunks
        assert result[0]["document_type"] == "txt"

    def test_retrieve_with_filters_calls_retriever_with_correct_parameters(
        self, vector_store, embedding_service
    ):
        """The filter dict reaches the Retriever as filter_payload."""
        mock_retriever = Mock()
        mock_retriever.retrieve.return_value = []

        with patch("app.rag.rag_service.Retriever", return_value=mock_retriever):
            service = RAGService(
                vector_store=vector_store, embedding_service=embedding_service
            )

            filters = {"document_type": "txt"}
            service.retrieve_with_filters("test query", filters, limit=10)

            mock_retriever.retrieve.assert_called_once_with(
                "test query", limit=10, filter_payload=filters
            )


class TestRAGServiceLifecycle:
    def test_close_calls_vector_store_close(self, vector_store, embedding_service):
        """close() is delegated to the vector store."""
        service = RAGService(
            vector_store=vector_store, embedding_service=embedding_service
        )

        service.close()

        vector_store.close.assert_called_once()

    def test_context_manager_closes_vector_store(self, vector_store, embedding_service):
        """`with RAGService(...)` closes the vector store on exit."""
        with RAGService(
            vector_store=vector_store, embedding_service=embedding_service
        ) as service:
            assert service.vector_store is vector_store

        vector_store.close.assert_called_once()


class TestRAGServiceIntegration:
    def test_integration_with_existing_retriever(self, vector_store, embedding_service):
        """The service wires both collaborators into the Task 018 Retriever."""
        with patch("app.rag.rag_service.Retriever") as mock_retriever_class:
            mock_retriever_instance = Mock()
            mock_retriever_class.return_value = mock_retriever_instance

            service = RAGService(
                vector_store=vector_store, embedding_service=embedding_service
            )

            assert service is not None
            assert service.vector_store is vector_store
            assert service.embedding_service is embedding_service
            assert service.retriever is mock_retriever_instance

            mock_retriever_class.assert_called_once_with(
                vector_store=vector_store,
                embedding_service=embedding_service,
            )
