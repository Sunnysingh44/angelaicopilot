"""Unit tests for the document parser."""

from pathlib import Path

import pytest

from app.parsers.exceptions import FileNotFoundError as ParserFileNotFoundError
from app.parsers.exceptions import UnsupportedDocumentError
from app.parsers.parser import DocumentParser, ParseResult

# tests/unit/test_parser.py -> parents[2] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_DOCS_DIR = PROJECT_ROOT / "data" / "test_docs"

PARSE_CASES = [
    pytest.param(TEST_DOCS_DIR / "Test_doc.docx", "docx", id="docx"),
    pytest.param(TEST_DOCS_DIR / "Test_pdf.pdf", "pdf", id="pdf"),
    pytest.param(TEST_DOCS_DIR / "Test_ppt.pptx", "pptx", id="pptx"),
]


@pytest.fixture(scope="module")
def parser() -> DocumentParser:
    return DocumentParser()


def test_parser_initialization(parser):
    assert isinstance(parser, DocumentParser)


def test_parse_nonexistent_file(parser):
    with pytest.raises(ParserFileNotFoundError):
        parser.parse(PROJECT_ROOT / "does_not_exist.pdf")


def test_parse_directory_raises(parser, tmp_path):
    # tmp_path exists but is a directory
    with pytest.raises(ParserFileNotFoundError):
        parser.parse(tmp_path)


def test_parse_unsupported_file_type(parser, tmp_path):
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("test content")

    with pytest.raises(UnsupportedDocumentError):
        parser.parse(txt_file)


@pytest.mark.parametrize(("document_path", "expected_type"), PARSE_CASES)
def test_parse_supported_document(parser, document_path, expected_type):
    if not document_path.exists():
        pytest.skip(f"Fixture missing: {document_path}")

    result = parser.parse(document_path)

    assert isinstance(result, ParseResult)
    assert result.parser == "docling"
    assert result.document_type == expected_type
    assert isinstance(result.markdown, str) and result.markdown.strip()
    assert result.pages >= 1
    assert result.processing_time > 0
    assert isinstance(result.checksum, str) and result.checksum
    # If checksums are SHA-256 hex, tighten to: assert len(result.checksum) == 64


def test_parse_is_deterministic(parser):
    pdf = TEST_DOCS_DIR / "Test_pdf.pdf"
    if not pdf.exists():
        pytest.skip(f"Fixture missing: {pdf}")

    first = parser.parse(pdf)
    second = parser.parse(pdf)

    assert first.checksum == second.checksum
    assert first.markdown == second.markdown
