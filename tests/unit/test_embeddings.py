"""Unit tests for app.embeddings.service.

The HTTP layer is exercised through an injected requests.Session stub,
so tests never touch the network and never patch globals. This module
replaces the former test_service.py, tests/unit/test_embeddings.py and
test_exceptions.py, which duplicated each other and disagreed about the
service defaults.

Fixtures construct Chunk with its full production signature
(chunk_index / start_offset / end_offset) - see make_chunk.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest
import requests

from app.core.exceptions import EmbeddingError
from app.embeddings.service import (
    EmbeddingConfig,
    EmbeddingResult,
    EmbeddingService,
)
from app.rag.chunking import Chunk

VECTOR = [0.1, 0.2, 0.3]


# -- helpers -------------------------------------------------------------


def make_response(payload: Any, status: int = 200) -> Mock:
    response = Mock(spec=requests.Response)
    response.status_code = status
    response.json.return_value = payload
    response.text = str(payload)
    return response


def make_session(*responses: Mock) -> Mock:
    session = Mock(spec=requests.Session)
    if responses:
        session.post.side_effect = list(responses)
    return session


# Production Chunk carries positional metadata; supply it once, here.
def make_chunk(id_: str = "chunk_1", content: str = "Some content") -> Chunk:
    return Chunk(
        chunk_id=id_,
        document_checksum=f"checksum_{id_}",
        content=content,
        chunk_index=0,
        start_offset=0,
        end_offset=len(content),
    )


@pytest.fixture()
def config() -> EmbeddingConfig:
    # Backoff base of zero keeps the retry tests sleep-free.
    return EmbeddingConfig(max_retries=2, backoff_base=0)


# -- configuration ---------------------------------------------------------


class TestConfiguration:
    def test_defaults(self):
        service = EmbeddingService()
        assert service.base_url == "http://localhost:11434"
        assert service.model == "nomic-embed-text"
        assert service.timeout == 60.0

    def test_legacy_kwargs_still_accepted(self):
        service = EmbeddingService(
            base_url="http://ollama:1234",
            model="mxbai-embed-large",
            timeout=15,
        )
        assert service.config.base_url == "http://ollama:1234"
        assert service.model == "mxbai-embed-large"
        assert service.timeout == 15

    @pytest.mark.parametrize(
        "overrides",
        [
            {"base_url": "   "},
            {"timeout": 0},
            {"connect_timeout": -1},
            {"batch_size": 0},
            {"max_retries": -1},
        ],
    )
    def test_invalid_config_rejected(self, overrides):
        with pytest.raises(ValueError):
            EmbeddingService(**overrides)


# -- single chunk ------------------------------------------------------------


class TestEmbedChunk:
    def test_success_preserves_identity_and_vector(self, config):
        session = make_session(make_response({"embeddings": [VECTOR]}))
        service = EmbeddingService(config=config, session=session)

        result = service.embed_chunk(make_chunk())

        assert isinstance(result, EmbeddingResult)
        assert result.chunk_id == "chunk_1"
        assert result.document_checksum == "checksum_chunk_1"
        assert result.embedding == VECTOR

    def test_vector_is_a_defensive_float_copy(self, config):
        payload = [0.5, 1, -0.25]  # note the int
        session = make_session(make_response({"embeddings": [payload]}))
        service = EmbeddingService(config=config, session=session)

        result = service.embed_chunk(make_chunk())
        payload.append(99.0)  # mutate the "wire" data afterwards

        assert result.embedding == [0.5, 1.0, -0.25]
        assert result.embedding is not payload

    @pytest.mark.parametrize("content", ["", "   ", "\n\t "])
    def test_blank_content_rejected(self, config, content):
        service = EmbeddingService(config=config, session=make_session())
        with pytest.raises(EmbeddingError, match="empty or whitespace-only chunk"):
            service.embed_chunk(make_chunk(content=content))


# -- transport ------------------------------------------------------------------


class TestTransport:
    def test_uses_batch_endpoint_with_input_list(self, config):
        session = make_session(make_response({"embeddings": [VECTOR, VECTOR]}))
        service = EmbeddingService(config=config, session=session)

        service.embed_chunks([make_chunk("a", "one"), make_chunk("b", "two")])

        assert session.post.call_count == 1
        url = session.post.call_args.args[0]
        payload = session.post.call_args.kwargs["json"]
        assert url.endswith("/api/embed")
        assert payload == {
            "model": "nomic-embed-text",
            "input": ["one", "two"],
        }

    def test_batches_are_split(self, config):
        session = make_session(
            make_response({"embeddings": [VECTOR, VECTOR]}),
            make_response({"embeddings": [VECTOR]}),
        )
        service = EmbeddingService(config=config, session=session, batch_size=2)

        chunks = [make_chunk(str(i), f"text {i}") for i in range(3)]
        results = service.embed_chunks(chunks)

        assert session.post.call_count == 2
        assert [r.chunk_id for r in results] == ["0", "1", "2"]

    def test_falls_back_to_legacy_endpoint_on_404(self, config):
        session = make_session(
            make_response("not found", status=404),
            make_response({"embedding": [0.1]}),
            make_response({"embedding": [0.2]}),
        )
        service = EmbeddingService(config=config, session=session)

        results = service.embed_chunks([make_chunk("a", "one"), make_chunk("b", "two")])

        urls = [c.args[0] for c in session.post.call_args_list]
        assert urls[0].endswith("/api/embed")
        assert all(u.endswith("/api/embeddings") for u in urls[1:])
        assert [r.embedding for r in results] == [[0.1], [0.2]]

        # The fallback is sticky: later calls skip the batch probe.
        session.post.side_effect = [make_response({"embedding": [0.3]})]
        service.embed_chunk(make_chunk("c", "three"))
        assert session.post.call_args.args[0].endswith("/api/embeddings")


# -- resilience -------------------------------------------------------------------


class TestResilience:
    def test_transient_connection_errors_are_retried(self, config):
        session = make_session()
        session.post.side_effect = [
            requests.ConnectionError("boom"),
            make_response({"embeddings": [VECTOR]}),
        ]
        service = EmbeddingService(config=config, session=session)

        assert service.embed_chunk(make_chunk()).embedding == VECTOR
        assert session.post.call_count == 2

    def test_timeout_is_retried(self, config):
        session = make_session()
        session.post.side_effect = [
            requests.Timeout("slow"),
            make_response({"embeddings": [VECTOR]}),
        ]
        service = EmbeddingService(config=config, session=session)

        assert service.embed_chunk(make_chunk()).embedding == VECTOR

    def test_retries_exhausted_keep_the_cause(self, config):
        session = make_session()
        cause = requests.ConnectionError("boom")
        session.post.side_effect = cause
        service = EmbeddingService(config=config, session=session)

        with pytest.raises(
            EmbeddingError, match="Failed to get embedding from Ollama"
        ) as info:
            service.embed_chunk(make_chunk())

        assert session.post.call_count == config.max_retries + 1
        assert info.value.__cause__ is cause  # 'raise ... from' preserved

    def test_5xx_is_retried_then_succeeds(self, config):
        session = make_session(
            make_response("upstream broke", status=502),
            make_response({"embeddings": [VECTOR]}),
        )
        service = EmbeddingService(config=config, session=session)

        assert service.embed_chunk(make_chunk()).embedding == VECTOR

    def test_4xx_fails_fast_without_retry(self, config):
        session = make_session(make_response({"error": "bad request"}, status=400))
        service = EmbeddingService(config=config, session=session)

        with pytest.raises(EmbeddingError, match="HTTP 400"):
            service.embed_chunk(make_chunk())
        assert session.post.call_count == 1


# -- payload validation ---------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize(
        ("payload", "message"),
        [
            ({"embeddings": "not-a-list"}, "is not a list"),
            ({"embeddings": [[]]}, "embedding is empty"),
            ({"embeddings": [[0.1, "x"]]}, "non-numeric"),
            ({"embeddings": [[0.1, True]]}, "non-numeric"),  # bool is int!
            ({"embeddings": [[0.1, float("inf")]]}, "non-finite"),
            (
                {"embeddings": [[0.1], [0.2]]},
                "2 embeddings for a batch of 1",
            ),
        ],
    )
    def test_bad_payloads_rejected(self, config, payload, message):
        session = make_session(make_response(payload))
        service = EmbeddingService(config=config, session=session)

        with pytest.raises(EmbeddingError, match=message):
            service.embed_chunk(make_chunk())

    def test_non_json_body(self, config):
        response = make_response(None)
        response.json.side_effect = ValueError("no json here")
        session = make_session(response)
        service = EmbeddingService(config=config, session=session)

        with pytest.raises(EmbeddingError, match="non-JSON"):
            service.embed_chunk(make_chunk())


# -- batch behaviour -------------------------------------------------------------------


class TestBatchBehaviour:
    def test_order_and_provenance_preserved(self, config):
        vectors = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
        session = make_session(make_response({"embeddings": vectors}))
        service = EmbeddingService(config=config, session=session)

        chunks = [make_chunk(str(i), f"content {i}") for i in range(3)]
        results = service.embed_chunks(chunks)

        assert [(r.chunk_id, r.embedding) for r in results] == [
            ("0", [0.1, 0.2]),
            ("1", [0.3, 0.4]),
            ("2", [0.5, 0.6]),
        ]

    def test_empty_input_makes_no_http_call(self, config):
        session = make_session()
        service = EmbeddingService(config=config, session=session)

        assert service.embed_chunks([]) == []
        session.post.assert_not_called()

    def test_close_releases_the_session(self, config):
        session = make_session()
        with EmbeddingService(config=config, session=session):
            pass
        session.close.assert_called_once()


# -- exception contract -------------------------------------------------------------------


class TestEmbeddingError:
    def test_message_preserved(self):
        with pytest.raises(EmbeddingError, match="Test message"):
            raise EmbeddingError("Test message")
