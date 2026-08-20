"""Unit tests for the QdrantVectorStore implementation."""

import dataclasses
import uuid
from unittest.mock import Mock, patch

import pytest
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, FilterSelector, VectorParams

from app.core.exceptions import EmbeddingError
from app.embeddings.service import EmbeddingResult
from app.rag.vector_store import QdrantVectorStore, VectorStoreConfig

DIM = 384
URL = "http://localhost:6333"
COLLECTION = "test_collection"


# Attribute names the chunk position and chunk text have gone by across
# EmbeddingResult revisions. Tests resolve the live names instead of
# freezing a snapshot of the dataclass.
_INDEX_CANDIDATES = ("chunk_index", "index", "chunk_number", "position", "sequence")
_CONTENT_CANDIDATES = (
    "content",
    "text",
    "chunk_text",
    "content_text",
    "raw_text",
    "body",
)


def _embedding_result_fields() -> frozenset:
    if dataclasses.is_dataclass(EmbeddingResult):
        return frozenset(f.name for f in dataclasses.fields(EmbeddingResult))
    return frozenset(getattr(EmbeddingResult, "__annotations__", {}))


def _first_declared(candidates) -> str | None:
    declared = _embedding_result_fields()
    for candidate in candidates:
        if candidate in declared:
            return candidate
    return None


def _index_field_name() -> str | None:
    return _first_declared(_INDEX_CANDIDATES)


def _content_field_name() -> str | None:
    return _first_declared(_CONTENT_CANDIDATES)


def make_chunk(
    chunk_id="chunk_1",
    checksum="checksum_1",
    index=0,
    dim=DIM,
    content="Test content",
    embedding=None,
):
    """Build a valid EmbeddingResult with individually overridable fields.

    Keyword arguments are routed through the field names the live
    EmbeddingResult actually declares, so a renamed or dropped attribute
    degrades gracefully instead of raising TypeError.
    """
    kwargs = {
        "chunk_id": chunk_id,
        "document_checksum": checksum,
        "embedding": [0.1] * dim if embedding is None else embedding,
    }
    text_field = _content_field_name()
    if text_field is not None:
        kwargs[text_field] = content
    index_field = _index_field_name()
    if index_field is not None:
        kwargs[index_field] = index
    return EmbeddingResult(**kwargs)


def make_config(**overrides):
    """VectorStoreConfig with sensible test defaults, partially overridden."""
    defaults = dict(url=URL, collection_name=COLLECTION, vector_size=DIM)
    return VectorStoreConfig(**{**defaults, **overrides})


class TestQdrantVectorStore:
    """Test cases for QdrantVectorStore."""

    @pytest.fixture
    def mock_client(self):
        """Mock Qdrant client whose collection already exists and matches."""
        with patch("app.rag.vector_store.QdrantClient") as client_cls:
            client = Mock()
            client.collection_exists.return_value = True
            info = Mock()
            info.config.params.vectors.size = DIM
            client.get_collection.return_value = info
            client_cls.return_value = client
            yield client

    @pytest.fixture
    def store(self, mock_client):
        """A vector store wired to the mocked client."""
        return QdrantVectorStore(make_config())

    # -- lifecycle ---------------------------------------------------

    def test_init_creates_collection_when_missing(self, mock_client):
        mock_client.collection_exists.return_value = False

        QdrantVectorStore(make_config())

        mock_client.create_collection.assert_called_once()
        kwargs = mock_client.create_collection.call_args.kwargs
        assert kwargs["collection_name"] == COLLECTION
        assert kwargs["vectors_config"] == VectorParams(
            size=DIM, distance=Distance.COSINE
        )
        mock_client.get_collection.assert_not_called()

    def test_init_reuses_compatible_collection(self, store, mock_client):
        mock_client.get_collection.assert_called_once_with(COLLECTION)
        mock_client.create_collection.assert_not_called()
        mock_client.recreate_collection.assert_not_called()

    def test_init_rejects_wrong_vector_size(self, mock_client):
        info = mock_client.get_collection.return_value
        info.config.params.vectors.size = 512

        with pytest.raises(EmbeddingError, match="vector size"):
            QdrantVectorStore(make_config())

        mock_client.create_collection.assert_not_called()
        mock_client.recreate_collection.assert_not_called()

    def test_close_releases_client(self, store, mock_client):
        store.close()

        mock_client.close.assert_called_once()

    # -- reads -------------------------------------------------------

    def test_collection_exists_delegates_to_client(self, store, mock_client):
        mock_client.collection_exists.return_value = False

        assert store.collection_exists() is False
        mock_client.collection_exists.assert_called_with(COLLECTION)

    def test_count_returns_exact_point_count(self, store, mock_client):
        mock_client.count.return_value = Mock(count=42)

        assert store.count() == 42
        kwargs = mock_client.count.call_args.kwargs
        assert kwargs["collection_name"] == COLLECTION
        assert kwargs["exact"] is True

    def test_count_returns_zero_when_collection_missing(self, store, mock_client):
        mock_client.count.side_effect = UnexpectedResponse(404, b"Not Found", b"", b"")

        assert store.count() == 0

    # -- upsert ------------------------------------------------------

    def test_upsert_empty_list_short_circuits(self, store, mock_client):
        assert store.upsert([]) == 0
        mock_client.upsert.assert_not_called()

    def test_upsert_valid_chunks(self, store, mock_client):
        chunks = [
            make_chunk(chunk_id="chunk_1", index=0, content="Test content 1"),
            make_chunk(chunk_id="chunk_2", index=1, content="Test content 2"),
        ]

        assert store.upsert(chunks) == 2

        mock_client.upsert.assert_called_once()
        kwargs = mock_client.upsert.call_args.kwargs
        assert kwargs["collection_name"] == COLLECTION
        assert kwargs["wait"] is True
        assert [p.payload["chunk_id"] for p in kwargs["points"]] == [
            "chunk_1",
            "chunk_2",
        ]
        if _content_field_name() is not None:
            assert [p.payload["content"] for p in kwargs["points"]] == [
                "Test content 1",
                "Test content 2",
            ]

    def test_upsert_point_ids_are_deterministic_uuids(self, store, mock_client):
        store.upsert([make_chunk(chunk_id="chunk_1")])
        first = mock_client.upsert.call_args.kwargs["points"][0].id

        mock_client.reset_mock()
        store.upsert([make_chunk(chunk_id="chunk_1")])
        second = mock_client.upsert.call_args.kwargs["points"][0].id

        assert first == second
        uuid.UUID(first)  # must be a legal Qdrant point ID

    def test_upsert_passes_uuid_chunk_ids_through(self, store, mock_client):
        chunk_id = str(uuid.uuid4())

        store.upsert([make_chunk(chunk_id=chunk_id)])

        point = mock_client.upsert.call_args.kwargs["points"][0]
        assert point.id == chunk_id
        assert point.payload["chunk_id"] == chunk_id

    def test_upsert_batches_large_writes(self, mock_client):
        store = QdrantVectorStore(make_config(batch_size=2))
        chunks = [make_chunk(chunk_id=f"chunk_{i}", index=i) for i in range(5)]

        assert store.upsert(chunks) == 5

        batches = [c.kwargs["points"] for c in mock_client.upsert.call_args_list]
        assert [len(batch) for batch in batches] == [2, 2, 1]

    def test_upsert_rejects_missing_chunk_id(self, store):
        with pytest.raises(EmbeddingError, match="Chunk ID is required"):
            store.upsert([make_chunk(chunk_id=None)])

    def test_upsert_rejects_missing_checksum(self, store):
        with pytest.raises(EmbeddingError, match="checksum is required"):
            store.upsert([make_chunk(checksum=None)])

    def test_upsert_rejects_missing_embedding(self, store):
        with pytest.raises(EmbeddingError, match="embedding is required"):
            store.upsert([make_chunk(embedding=[])])

    def test_upsert_rejects_wrong_vector_size(self, store):
        with pytest.raises(EmbeddingError, match="Vector dimension mismatch"):
            store.upsert([make_chunk(dim=100)])

    def test_upsert_omits_absent_provenance_from_payload(self, store, mock_client):
        store.upsert([make_chunk()])

        payload = mock_client.upsert.call_args.kwargs["points"][0].payload
        expected = {"chunk_id", "document_checksum"}
        if _content_field_name() is not None:
            expected.add("content")
        if _index_field_name() is not None:
            expected.add("chunk_index")
        assert set(payload) == expected
        assert not {"filename", "document_type", "section", "page"} & set(payload)

    # -- delete ------------------------------------------------------

    def test_delete_document_counts_then_deletes(self, store, mock_client):
        mock_client.count.return_value = Mock(count=3)

        assert store.delete_document("checksum_1") == 3

        kwargs = mock_client.delete.call_args.kwargs
        assert kwargs["collection_name"] == COLLECTION
        assert kwargs["wait"] is True
        selector = kwargs["points_selector"]
        assert isinstance(selector, FilterSelector)
        condition = selector.filter.must[0]
        assert condition.key == "document_checksum"
        assert condition.match.value == "checksum_1"

    def test_delete_document_skips_delete_without_matches(self, store, mock_client):
        mock_client.count.return_value = Mock(count=0)

        assert store.delete_document("checksum_1") == 0
        mock_client.delete.assert_not_called()

    def test_delete_document_rejects_empty_checksum(self, store):
        with pytest.raises(EmbeddingError, match="checksum is required"):
            store.delete_document("")
