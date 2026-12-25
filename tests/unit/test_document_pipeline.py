"""Unit tests for the DocumentPipeline class."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.database.catalogue import DocumentCatalogue
from app.parsers.parser import ParseResult
from app.services.document_pipeline import (
    BatchReport,
    DocumentPipeline,
    PipelineError,
)


@pytest.fixture
def temp_dirs(tmp_path):
    """Create temporary directories for testing."""
    db_dir = tmp_path / "db"
    output_dir = tmp_path / "output"
    db_dir.mkdir()
    output_dir.mkdir()
    return {"db_dir": db_dir, "output_dir": output_dir}


@pytest.fixture
def pipeline(temp_dirs):
    """Create a DocumentPipeline instance for testing."""
    return DocumentPipeline(temp_dirs["db_dir"] / "test.db", temp_dirs["output_dir"])


@pytest.fixture
def sample_pdf_file(tmp_path):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_text("This is a sample PDF content for testing.")
    return pdf_file


@pytest.fixture
def sample_docx_file(tmp_path):
    docx_file = tmp_path / "sample.docx"
    docx_file.write_text("This is a sample DOCX content for testing.")
    return docx_file


def test_pipeline_initialization(pipeline, temp_dirs):
    """The pipeline wires up a catalogue and an output root."""
    assert isinstance(pipeline.catalogue, DocumentCatalogue)
    assert pipeline.output_root == temp_dirs["output_dir"]


@patch("app.services.document_pipeline.sha256")
@patch("app.services.document_pipeline.export_markdown")
@patch("app.services.document_pipeline.extract_metadata")
def test_process_document_new_file(
    mock_extract_metadata,
    mock_export_markdown,
    mock_sha256,
    pipeline,
    sample_pdf_file,
):
    """A new document runs every stage and is stored."""
    mock_sha256.return_value = "test_checksum_123"
    parse_result = MagicMock(markdown="parsed markdown content")
    pipeline.parser = MagicMock(parse=MagicMock(return_value=parse_result))

    base_metadata = MagicMock(checksum="parse_checksum_456")
    stored_metadata = MagicMock(name="stored")
    mock_extract_metadata.return_value = base_metadata
    mock_export_markdown.return_value = Path("/fake/output/path.md")

    with (
        patch(
            "app.services.document_pipeline.replace", return_value=stored_metadata
        ) as mock_replace,
        patch.object(pipeline.catalogue, "get", return_value=None) as mock_get,
        patch.object(pipeline.catalogue, "upsert") as mock_upsert,
    ):
        result = pipeline.process_document(sample_pdf_file)

    mock_sha256.assert_called_once_with(sample_pdf_file)
    pipeline.parser.parse.assert_called_once_with(sample_pdf_file)
    mock_extract_metadata.assert_called_once_with(sample_pdf_file, parse_result)
    mock_export_markdown.assert_called_once_with(
        parse_result.markdown, sample_pdf_file, pipeline.output_root
    )
    # One catalogue read replaces the old exists() + get() pair.
    mock_get.assert_called_once_with("test_checksum_123")
    # Immutable update instead of in-place mutation.
    mock_replace.assert_called_once_with(
        base_metadata,
        checksum="test_checksum_123",
        markdown_path="/fake/output/path.md",
    )
    mock_upsert.assert_called_once_with(stored_metadata)
    assert result is stored_metadata


@patch("app.services.document_pipeline.sha256")
def test_process_document_already_processed(mock_sha256, pipeline, sample_pdf_file):
    """A known checksum short-circuits: no parsing, existing record returned."""
    mock_sha256.return_value = "test_checksum_123"
    existing = MagicMock(name="existing_record")
    pipeline.parser = MagicMock()

    with patch.object(pipeline.catalogue, "get", return_value=existing) as mock_get:
        result = pipeline.process_document(sample_pdf_file)

    mock_get.assert_called_once_with("test_checksum_123")
    pipeline.parser.parse.assert_not_called()
    assert result is existing


def test_process_document_file_not_found(pipeline):
    """A missing path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        pipeline.process_document("/path/that/does/not/exist.pdf")


def test_process_document_not_a_file(pipeline, tmp_path):
    """A directory is rejected with FileNotFoundError as well."""
    directory = tmp_path / "some_directory"
    directory.mkdir()

    with pytest.raises(FileNotFoundError):
        pipeline.process_document(directory)


def test_stage_failure_is_wrapped_in_pipeline_error(pipeline, sample_pdf_file):
    """A failing stage becomes a PipelineError that keeps the cause chain."""
    boom = ValueError("parser exploded")
    pipeline.parser = MagicMock(parse=MagicMock(side_effect=boom))

    with (
        patch("app.services.document_pipeline.sha256", return_value="abc"),
        patch.object(pipeline.catalogue, "get", return_value=None),
    ):
        with pytest.raises(PipelineError) as excinfo:
            pipeline.process_document(sample_pdf_file)

    assert excinfo.value.stage == "parse"
    assert excinfo.value.path == sample_pdf_file
    assert excinfo.value.__cause__ is boom


def test_process_documents_multiple(pipeline, sample_pdf_file, sample_docx_file):
    """A clean batch lands every document in report.processed."""
    with patch.object(
        pipeline, "_process_one", return_value=(MagicMock(), False)
    ) as mock_one:
        report = pipeline.process_documents([sample_pdf_file, sample_docx_file])

    assert isinstance(report, BatchReport)
    assert mock_one.call_count == 2
    assert len(report.processed) == 2
    assert report.ok


def test_process_documents_with_error(pipeline, sample_pdf_file):
    """One failure is recorded but never aborts the batch."""
    side_effects = [
        (MagicMock(), False),
        FileNotFoundError("File not found"),
    ]
    with patch.object(pipeline, "_process_one", side_effect=side_effects):
        report = pipeline.process_documents([sample_pdf_file, sample_pdf_file])

    assert len(report.processed) == 1
    assert len(report.failed) == 1
    failed_path, failed_exc = report.failed[0]
    assert isinstance(failed_exc, FileNotFoundError)
    assert not report.ok


def test_skipped_documents_are_reported(pipeline, sample_pdf_file):
    """Already-catalogued documents are reported as skipped, not processed."""
    existing = MagicMock(name="existing")
    with patch.object(pipeline, "_process_one", return_value=(existing, True)):
        report = pipeline.process_documents([sample_pdf_file])

    assert report.skipped == [existing]
    assert report.processed == []
    assert report.ok


def test_context_manager_closes_catalogue(temp_dirs):
    """Leaving the context releases the catalogue's database handle."""
    with patch.object(DocumentCatalogue, "close", create=True) as mock_close:
        with DocumentPipeline(temp_dirs["db_dir"] / "x.db", temp_dirs["output_dir"]):
            pass

    mock_close.assert_called_once()


def test_same_stem_documents_keep_their_own_markdown(pipeline, tmp_path):
    """Each catalogue record points at the Markdown of its own source."""
    pipeline.catalogue.initialise()
    pipeline.parser = MagicMock()
    pipeline.parser.parse.side_effect = lambda path: ParseResult(
        markdown=path.read_text(),
        pages=1,
        document_type="unknown",
        parser="stub",
        processing_time=0.0,
        checksum="",
    )
    sources = [tmp_path / "deck.pdf", tmp_path / "deck.docx"]
    for source in sources:
        source.write_text(f"content of {source.name}")

    report = pipeline.process_documents(sources)

    assert report.ok
    for source, record in zip(sources, report.processed, strict=True):
        assert Path(record.markdown_path).read_text() == f"content of {source.name}"


def test_markdown_source_is_rejected_before_export(pipeline, tmp_path):
    """A .md source fails at parse, so it never reaches the exporter."""
    pipeline.catalogue.initialise()
    source = tmp_path / "notes.md"
    source.write_text("# Notes")

    with pytest.raises(PipelineError) as error:
        pipeline.process_document(source)

    assert error.value.stage == "parse"
    assert not list(pipeline.output_root.rglob("*.md"))
