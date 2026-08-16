"""Unit tests for the document parser."""

import os
import re
from pathlib import Path

import pytest

from app.parsers.exceptions import FileNotFoundError as ParserFileNotFoundError
from app.parsers.exceptions import UnsupportedDocumentError
from app.parsers.parser import DocumentParser, ParseResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_DOCS_DIR = PROJECT_ROOT / "data" / "test_docs"

# The catalogue dedups on this string — pin the format where it is produced.
SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def require_fixture(path: Path) -> Path:
    """One place decides what a missing repo fixture means."""
    if not path.exists():
        if os.environ.get("CI"):
            pytest.fail(f"Fixture missing: {path}")
        pytest.skip(f"Fixture missing: {path}")
    return path


PARSE_CASES = [
    pytest.param("Test_doc.docx", "docx", id="docx"),
    pytest.param("Test_pdf.pdf", "pdf", id="pdf"),
    pytest.param("Test_ppt.pptx", "pptx", id="pptx"),
]


@pytest.fixture(scope="module")
def parser() -> DocumentParser:
    return DocumentParser()


def test_parse_nonexistent_file(parser):
    with pytest.raises(ParserFileNotFoundError):
        parser.parse(PROJECT_ROOT / "does_not_exist.pdf")


def test_parse_directory_raises(parser, tmp_path):
    with pytest.raises(ParserFileNotFoundError):
        parser.parse(tmp_path)


@pytest.mark.parametrize("extension", [".txt", ".jpg", ".zip"])
def test_parse_unsupported_file_type(parser, tmp_path, extension):
    bad_file = tmp_path / f"test{extension}"
    bad_file.write_text("test content")

    with pytest.raises(UnsupportedDocumentError):
        parser.parse(bad_file)


@pytest.mark.parametrize(("filename", "expected_type"), PARSE_CASES)
def test_parse_supported_document(parser, filename, expected_type):
    document_path = require_fixture(TEST_DOCS_DIR / filename)

    result = parser.parse(document_path)

    assert isinstance(result, ParseResult)
    assert result.parser == "docling"
    assert result.document_type == expected_type
    assert isinstance(result.markdown, str) and result.markdown.strip()
    # Fixtures are committed — assert a known phrase here, e.g.:
    # assert "expected phrase" in result.markdown.lower()
    assert result.pages >= 1
    assert result.processing_time > 0
    assert SHA256_HEX.fullmatch(
        result.checksum
    ), f"unexpected checksum format: {result.checksum!r}"


@pytest.mark.slow
def test_parse_is_deterministic(parser):
    pdf = require_fixture(TEST_DOCS_DIR / "Test_pdf.pdf")

    first = parser.parse(pdf)
    second = parser.parse(pdf)

    assert first.checksum == second.checksum
    assert first.markdown == second.markdown
