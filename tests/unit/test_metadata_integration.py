"""
Integration tests for metadata extraction functionality.
These tests use the actual test documents in data/test_docs/
"""

from datetime import datetime
from pathlib import Path

import pytest

from app.core.metadata import DocumentMetadata, extract_metadata
from app.parsers.parser import ParseResult


def test_metadata_extraction_with_real_documents():
    """Test metadata extraction with actual test documents."""

    # Define test documents and their expected types
    test_cases = [
        # (filename_pattern, expected_document_type, file_extension)
        ("sample_company_pitch_deck", "pitch_deck", ".pdf"),
        ("acme_corporation_pitch_deck", "pitch_deck", ".docx"),
        ("startup_idea_pitch_deck", "pitch_deck", ".pptx"),
        ("tech_company_pitch_deck", "pitch_deck", ".pdf"),
        ("company_business_plan", "business_plan", ".pdf"),
        ("marketing_business_plan", "business_plan", ".pptx"),
        ("annual_financial_statement", "financials", ".docx"),
        ("quarterly_financial_report", "financials", ".pdf"),
        ("financial_plan", "financials", ".docx"),
        ("market_research_report", "market_research", ".pdf"),
        ("industry_market_research", "market_research", ".pptx"),
        ("consumer_research_analysis", "market_research", ".docx"),
        ("shareholders_agreement", "shareholders_agreement", ".pdf"),
        ("shareholder_agreement", "shareholders_agreement", ".docx"),
        ("business_article", "articles", ".pdf"),
        ("businesses_article", "articles", ".docx"),
        ("Test_pdf", "unknown", ".pdf"),
        ("Test_ppt", "unknown", ".pptx"),
        ("Test_doc", "unknown", ".docx"),
        ("random_document", "unknown", ".txt"),
        ("unknown_type", "unknown", ".pdf"),
    ]

    # Get the path to test documents
    test_docs_path = Path("data/test_docs")

    # Verify test directory exists
    assert test_docs_path.exists(), "Test documents directory not found"

    # Test each document
    for filename_prefix, expected_type, extension in test_cases:
        # Look for matching files
        matching_files = list(test_docs_path.glob(f"{filename_prefix}*"))

        if matching_files:
            # Use the first matching file
            file_path = matching_files[0]

            # Create a mock parse result for this file
            parse_result = ParseResult(
                markdown=f"# {filename_prefix}\n\nTest content for {filename_prefix}",
                pages=(
                    1 if extension == ".pdf" else 5
                ),  # Different page counts for different types
                document_type=extension[1:],  # Remove the dot
                parser="docling",
                processing_time=1.0,
                checksum="test_checksum_for_" + filename_prefix,
            )

            # Extract metadata
            try:
                metadata = extract_metadata(file_path, parse_result)

                # Verify basic metadata
                assert isinstance(metadata, DocumentMetadata)
                assert metadata.filename == file_path.name
                assert metadata.extension == extension[1:]  # Remove the dot
                assert metadata.size_bytes > 0
                assert metadata.pages > 0
                assert metadata.document_type == expected_type
                assert metadata.parser == "docling"
                assert metadata.processing_time == 1.0
                assert isinstance(metadata.processed, datetime)

                print(f"✓ Successfully processed: {file_path.name} -> {expected_type}")

            except Exception as e:
                print(f"✗ Failed to process: {file_path.name} - {str(e)}")
                raise
        else:
            print(f"⚠ No matching file found for pattern: {filename_prefix}")


def test_metadata_extraction_with_file_validation():
    """Test metadata extraction with file validation."""

    test_docs_path = Path("data/test_docs")

    # Test with a valid file
    test_file = test_docs_path / "sample_company_pitch_deck.pdf"

    if test_file.exists():
        parse_result = ParseResult(
            markdown="# Sample Company Pitch Deck\n\nContent here...",
            pages=5,
            document_type="pdf",
            parser="docling",
            processing_time=2.5,
            checksum="test_checksum",
        )

        metadata = extract_metadata(test_file, parse_result)

        assert metadata.filename == "sample_company_pitch_deck.pdf"
        assert metadata.extension == "pdf"
        assert metadata.size_bytes > 0
        assert metadata.document_type == "pitch_deck"
        assert metadata.parser == "docling"
        assert metadata.processing_time == 2.5
        assert isinstance(metadata.processed, datetime)

        print("✓ Valid file metadata extraction test passed")
    else:
        print("⚠ sample_company_pitch_deck.pdf not found for testing")


def test_metadata_extraction_edge_cases():
    """Test metadata extraction with edge cases."""

    test_docs_path = Path("data/test_docs")

    # Test with a simple text file
    test_file = test_docs_path / "random_document.txt"

    if test_file.exists():
        parse_result = ParseResult(
            markdown="# Random Document\n\nContent here...",
            pages=1,
            document_type="txt",
            parser="docling",
            processing_time=0.5,
            checksum="test_checksum",
        )

        metadata = extract_metadata(test_file, parse_result)

        assert metadata.filename == "random_document.txt"
        assert metadata.extension == "txt"
        assert metadata.size_bytes > 0
        assert metadata.document_type == "unknown"  # Should be unknown for txt files
        assert metadata.parser == "docling"

        print("✓ Edge case test passed")
    else:
        print("⚠ random_document.txt not found for testing")


def test_metadata_extraction_error_handling():
    """Test metadata extraction error handling."""

    # Test with non-existent file
    non_existent_file = Path("data/test_docs/non_existent_file.pdf")

    parse_result = ParseResult(
        markdown="# Test\n\nContent here...",
        pages=1,
        document_type="pdf",
        parser="docling",
        processing_time=1.0,
        checksum="test_checksum",
    )

    with pytest.raises(FileNotFoundError):
        extract_metadata(non_existent_file, parse_result)

    print("✓ Error handling test passed")


if __name__ == "__main__":
    print("Running metadata integration tests...")
    test_metadata_extraction_with_real_documents()
    test_metadata_extraction_with_file_validation()
    test_metadata_extraction_edge_cases()
    test_metadata_extraction_error_handling()
    print("All integration tests completed!")
