from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.parsers.parser import ParseResult


@dataclass
class DocumentMetadata:
    """Metadata for a parsed document."""

    filename: str
    extension: str
    checksum: str
    size_bytes: int
    pages: int
    document_type: str
    parser: str
    processed: datetime
    processing_time: float
    company: str | None = None
    original_path: str | None = None
    markdown_path: str | None = None


def extract_metadata(path: Path, parse_result: ParseResult) -> DocumentMetadata:
    """
    Extract deterministic metadata from a parsed document.

    Args:
        path: Path to the document file
        parse_result: Result from document parsing

    Returns:
        DocumentMetadata containing extracted metadata

    Raises:
        FileNotFoundError: If the file does not exist
        ValueError: If the parse_result is invalid
    """
    # Validate inputs
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if not path.is_file():
        raise FileNotFoundError(f"Document is not a file: {path}")

    if not isinstance(parse_result, ParseResult):
        raise ValueError("Invalid parse result")

    # Get file information
    filename = path.name
    extension = path.suffix.lower()[1:] if path.suffix else ""
    size_bytes = path.stat().st_size
    pages = parse_result.pages
    parser = parse_result.parser
    processing_time = parse_result.processing_time

    # Calculate checksum using existing function
    checksum = parse_result.checksum

    # Determine document type
    document_type = _determine_document_type(filename, parse_result.markdown)

    # Extract company name
    company = _extract_company_name(filename, parse_result.markdown)

    # Create metadata with UTC timestamp
    processed = datetime.now(timezone.utc).replace(tzinfo=None)

    # Return metadata
    return DocumentMetadata(
        filename=filename,
        extension=extension,
        checksum=checksum,
        size_bytes=size_bytes,
        pages=pages,
        document_type=document_type,
        parser=parser,
        processed=processed,
        processing_time=processing_time,
        company=company,
    )


def _determine_document_type(filename: str, markdown_content: str) -> str:
    """
    Determine document type using deterministic rules.

    Args:
        filename: Name of the document file
        markdown_content: Content of the document

    Returns:
        Document type as string
    """
    # Convert filename to lowercase for matching
    filename_lower = filename.lower()

    # Check for specific keywords in filename
    if "pitch" in filename_lower and "deck" in filename_lower:
        return "pitch_deck"
    if "financial" in filename_lower:
        return "financials"
    if "article" in filename_lower:
        return "articles"
    if "shareholder" in filename_lower or "shareholders" in filename_lower:
        return "shareholders_agreement"
    if "business" in filename_lower and "plan" in filename_lower:
        return "business_plan"

    # For market research documents, check if "research" is present
    # and if it's likely a market research document based on context
    if "research" in filename_lower:
        # Check if it's market research by looking for related terms
        if "market" in filename_lower or any(
            word in filename_lower for word in ["consumer", "industry", "marketplace"]
        ):
            return "market_research"
        elif any(
            word in filename_lower for word in ["analysis", "study", "report", "survey"]
        ):
            # If it contains research-related terms, check if it's market research
            if "market" in filename_lower:
                return "market_research"
            else:
                # For now, we'll be more conservative and return unknown for generic research
                # unless it's explicitly market-related
                pass

    # Check for document type indicators in content
    content_lower = markdown_content.lower()
    if "pitch deck" in content_lower:
        return "pitch_deck"
    if "financial" in content_lower and (
        "report" in content_lower or "statement" in content_lower
    ):
        return "financials"
    if "business plan" in content_lower:
        return "business_plan"
    if "market research" in content_lower:
        return "market_research"

    # Default to unknown
    return "unknown"


def _extract_company_name(filename: str, markdown_content: str) -> str | None:
    """
    Extract company name from filename or content.

    Args:
        filename: Name of the document file
        markdown_content: Content of the document

    Returns:
        Company name if found, None otherwise
    """
    # Try to extract from filename first
    # This is a simple implementation - could be enhanced
    filename_lower = filename.lower()

    # Look for common company name patterns
    # This is a basic approach - more sophisticated parsing could be added
    if "company" in filename_lower:
        return "Company"  # Placeholder - real implementation would be more complex

    return None
