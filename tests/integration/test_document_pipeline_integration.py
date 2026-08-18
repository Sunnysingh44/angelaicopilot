"""Integration tests for the document pipeline and processor.

Collected as ``test_integration.py`` — the previous name,
``run_integration_tests.py``, matched neither of pytest's default
patterns (``test_*.py`` / ``*_test.py``) and the file had no
``__main__`` runner, so the suite only ran when invoked by hand.

Run with::

    pytest test_integration.py -v
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.document import Document
from src.document_pipeline import DocumentPipeline
from src.document_processor import DocumentProcessingError, DocumentProcessor

SAMPLE = "This is a test document for integration testing."


def _write(path: Path, text: str) -> Path:
    """Write *text* with an explicit codec and return the path."""
    path.write_text(text, encoding="utf-8")
    return path


# -- round trips ---------------------------------------------------------


def test_document_pipeline_integration(tmp_path: Path) -> None:
    """A file goes in; an equal Document comes out."""
    test_file = _write(tmp_path / "test_document.txt", SAMPLE)

    with DocumentPipeline() as pipeline:
        result = pipeline.process_document(test_file)

    assert isinstance(result, Document)
    assert result.file_path == test_file
    assert result.content == SAMPLE
    assert result.checksum == hashlib.md5(test_file.read_bytes()).hexdigest()


def test_duplicate_document_handling(tmp_path: Path) -> None:
    """The same file twice: equal digests, both copies tracked."""
    test_file = _write(tmp_path / "test_duplicate.txt", "Duplicate me.")

    with DocumentPipeline() as pipeline:
        first = pipeline.process_document(test_file)
        second = pipeline.process_document(test_file)

        assert first.checksum == second.checksum
        assert second.content == first.content
        assert len(pipeline) == 2


def test_checksum_matches_raw_file_bytes(tmp_path: Path) -> None:
    """The checksum covers the bytes on disk, not a re-encoded copy."""
    test_file = _write(
        tmp_path / "integrity_test.txt", "Test content for integrity check"
    )
    expected = hashlib.md5(test_file.read_bytes()).hexdigest()

    with DocumentPipeline() as pipeline:
        result = pipeline.process_document(test_file)

    assert result.checksum == expected


def test_source_file_is_not_mutated(tmp_path: Path) -> None:
    """Processing is read-only: the source survives byte-for-byte."""
    test_file = _write(tmp_path / "readonly.txt", SAMPLE)
    before = test_file.read_bytes()

    with DocumentPipeline() as pipeline:
        pipeline.process_document(test_file)

    assert test_file.read_bytes() == before


# -- lifecycle -----------------------------------------------------------


def test_pipeline_context_manager(tmp_path: Path) -> None:
    """``with`` returns the same instance and cleans up on exit."""
    scratch = tmp_path / "scratch"

    with DocumentPipeline(temp_dir=scratch) as pipeline:
        assert pipeline.temp_dir == scratch
        assert scratch.is_dir()
        pipeline.process_document(_write(scratch / "note.txt", "ephemeral"))
        assert len(pipeline) == 1

    assert not scratch.exists()  # temp dir removed on __exit__
    assert len(pipeline) == 0  # tracked documents cleared


# -- batch & processor ---------------------------------------------------


def test_batch_processing(tmp_path: Path) -> None:
    """process_documents() streams every file in the batch."""
    files = [
        _write(tmp_path / f"doc_{i}.txt", f"document number {i}") for i in range(3)
    ]

    with DocumentPipeline() as pipeline:
        processed = list(pipeline.process_documents(files))

        # State assertions live INSIDE the context: __exit__ runs cleanup().
        assert [doc.content for doc in processed] == [
            f"document number {i}" for i in range(3)
        ]
        assert len(pipeline) == 3

    # After exit, cleanup() has run by design — pin that too.
    assert len(pipeline) == 0
    assert pipeline.temp_dir is None


def test_document_processor_integration(tmp_path: Path) -> None:
    """The processor reads, decodes and checksums without the pipeline."""
    test_file = _write(tmp_path / "processor_test.txt", "Test content for processor")

    result = DocumentProcessor().process_document(test_file)

    assert result.content == "Test content for processor"
    assert result.checksum == hashlib.md5(test_file.read_bytes()).hexdigest()


# -- failure paths -------------------------------------------------------


def test_missing_file_raises(tmp_path: Path) -> None:
    """A missing file fails fast, with the path in the message."""
    with DocumentPipeline() as pipeline:
        with pytest.raises(FileNotFoundError, match="Document not found"):
            pipeline.process_document(tmp_path / "nope.txt")


def test_unicode_content_round_trips(tmp_path: Path) -> None:
    """Non-ASCII text survives the read → decode → checksum trip."""
    text = "Café — 文档 — 📄"
    test_file = _write(tmp_path / "unicode.txt", text)

    with DocumentPipeline() as pipeline:
        result = pipeline.process_document(test_file)

    assert result.content == text
    assert result.checksum == hashlib.md5(text.encode("utf-8")).hexdigest()


def test_binary_file_is_rejected(tmp_path: Path) -> None:
    """Bytes that are not decodable raise DocumentProcessingError."""
    blob = tmp_path / "scan.bin"
    blob.write_bytes(b"\xff\xfe\x00\xba\xda")

    with pytest.raises(DocumentProcessingError, match="not decodable"):
        DocumentProcessor().process_document(blob)
