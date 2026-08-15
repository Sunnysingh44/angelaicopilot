"""
Tests for metadata extraction functionality.
"""

from datetime import datetime
from unittest.mock import Mock

import pytest

from app.core.metadata import extract_metadata
from app.parsers.parser import ParseResult


def create_mock_path(filename: str, suffix: str, size_bytes: int) -> Mock:
    """Create a mock file path for testing."""
    mock_path = Mock()
    mock_path.name = filename
    mock_path.suffix = suffix
    mock_path.exists.return_value = True
    mock_path.is_file.return_value = True
    mock_path.stat.return_value.st_size = size_bytes
    return mock_path


def create_parse_result(
    markdown: str, pages: int, document_type: str, processing_time: float, checksum: str
) -> ParseResult:
    """Create a ParseResult for testing."""
    return ParseResult(
        markdown=markdown,
        pages=pages,
        document_type=document_type,
        parser="docling",
        processing_time=processing_time,
        checksum=checksum,
    )


def test_extract_metadata_pdf():
    """Test metadata extraction for PDF document."""
    mock_path = create_mock_path("sample_company_pitch_deck.pdf", ".pdf", 1024)
    parse_result = create_parse_result(
        "# Sample Company Presentation\n\nContent here...",
        5,
        "pdf",
        2.5,
        "abc123checksum",
    )

    metadata = extract_metadata(mock_path, parse_result)

    assert metadata.filename == "sample_company_pitch_deck.pdf"
    assert metadata.extension == "pdf"
    assert metadata.size_bytes == 1024
    assert metadata.pages == 5
    assert metadata.document_type == "pitch_deck"
    assert metadata.parser == "docling"
    assert metadata.processing_time == 2.5
    assert isinstance(metadata.processed, datetime)
    assert metadata.processed.tzinfo is None  # UTC naive datetime


def test_extract_metadata_docx():
    """Test metadata extraction for DOCX document."""
    mock_path = create_mock_path("company_business_plan.docx", ".docx", 2048)
    parse_result = create_parse_result(
        "# Company Business Plan\n\nContent here...", 10, "docx", 3.2, "def456checksum"
    )

    metadata = extract_metadata(mock_path, parse_result)

    assert metadata.filename == "company_business_plan.docx"
    assert metadata.extension == "docx"
    assert metadata.size_bytes == 2048
    assert metadata.pages == 10
    assert metadata.document_type == "business_plan"
    assert metadata.parser == "docling"
    assert metadata.processing_time == 3.2
    assert isinstance(metadata.processed, datetime)
    assert metadata.processed.tzinfo is None  # UTC naive datetime


def test_extract_metadata_pptx():
    """Test metadata extraction for PPTX document."""
    mock_path = create_mock_path("market_research_presentation.pptx", ".pptx", 4096)
    parse_result = create_parse_result(
        "# Market Research Report\n\nContent here...", 15, "pptx", 4.1, "ghi789checksum"
    )

    metadata = extract_metadata(mock_path, parse_result)

    assert metadata.filename == "market_research_presentation.pptx"
    assert metadata.extension == "pptx"
    assert metadata.size_bytes == 4096
    assert metadata.pages == 15
    assert metadata.document_type == "market_research"
    assert metadata.parser == "docling"
    assert metadata.processing_time == 4.1
    assert isinstance(metadata.processed, datetime)
    assert metadata.processed.tzinfo is None  # UTC naive datetime


def test_extract_metadata_unknown_type():
    """Test metadata extraction for unknown document type."""
    mock_path = create_mock_path("random_document.txt", ".txt", 512)
    parse_result = create_parse_result(
        "# Random Document\n\nContent here...", 3, "unknown", 1.0, "jkl012checksum"
    )

    metadata = extract_metadata(mock_path, parse_result)

    assert metadata.filename == "random_document.txt"
    assert metadata.extension == "txt"
    assert metadata.size_bytes == 512
    assert metadata.document_type == "unknown"
    assert metadata.parser == "docling"
    assert metadata.processing_time == 1.0
    assert isinstance(metadata.processed, datetime)
    assert metadata.processed.tzinfo is None  # UTC naive datetime


def test_extract_metadata_file_not_found():
    """Test metadata extraction with non-existent file."""
    mock_path = Mock()
    mock_path.exists.return_value = False
    parse_result = create_parse_result(
        "# Test Document\n\nContent here...", 1, "pdf", 0.5, "mno345checksum"
    )

    with pytest.raises(FileNotFoundError):
        extract_metadata(mock_path, parse_result)


def test_extract_metadata_invalid_parse_result():
    """Test metadata extraction with invalid parse result."""
    mock_path = create_mock_path("test.pdf", ".pdf", 1024)

    with pytest.raises(ValueError):
        extract_metadata(mock_path, "not_a_parse_result")


def test_extract_metadata_company_placeholder():
    """Filenames containing 'company' get the placeholder company value."""
    mock_path = create_mock_path("acme_company_pitch_deck.pdf", ".pdf", 1024)
    parse_result = create_parse_result(
        "# Acme Company\n\nContent here...", 1, "pdf", 0.5, "pqr678checksum"
    )

    metadata = extract_metadata(mock_path, parse_result)

    assert metadata.filename == "acme_company_pitch_deck.pdf"
    assert metadata.company == "Company"  # matches the placeholder implementation


def test_extract_metadata_no_company_marker_returns_none():
    """Filenames without the 'company' marker yield company=None (placeholder)."""
    mock_path = create_mock_path("acme_corporation_pitch_deck.pdf", ".pdf", 1024)
    parse_result = create_parse_result(
        "# Acme Corporation\n\nContent here...", 1, "pdf", 0.5, "pqr678checksum"
    )

    metadata = extract_metadata(mock_path, parse_result)

    assert metadata.filename == "acme_corporation_pitch_deck.pdf"
    assert metadata.company is None
