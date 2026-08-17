"""
Unified document parser for business documents.

This module provides a single parser capable of parsing supported business
documents (PDF, DOCX, PPTX, XLSX) into Markdown using Docling and other libraries.
"""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

from docling.document_converter import DocumentConverter

from app.parsers.exceptions import (
    FileNotFoundError,
    ParsingError,
    UnsupportedDocumentError,
)
from app.parsers.xlsx_parser import XlsxParser


@dataclass
class ParseResult:
    """Result of document parsing."""

    markdown: str
    pages: int
    document_type: str
    parser: str
    processing_time: float
    checksum: str


class DocumentParser:
    """Unified document parser for business documents."""

    def __init__(self):
        """Initialize the document parser."""
        self._converter = DocumentConverter()
        self._xlsx_parser = XlsxParser()

    def parse(self, path: Path) -> ParseResult:
        """
        Parse a document file into Markdown.

        Args:
            path: Path to the document file

        Returns:
            ParseResult containing the parsed content and metadata

        Raises:
            FileNotFoundError: If the file does not exist
            UnsupportedDocumentError: If the document type is not supported
            ParsingError: If parsing fails
        """
        # Check if file exists
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        # Check if file is readable
        if not path.is_file():
            raise FileNotFoundError(f"Document is not a file: {path}")

        # Get file extension
        extension = path.suffix.lower()

        # Handle different file types
        if extension == ".xlsx":
            # Use XLSX parser for Excel files
            return self._xlsx_parser.parse(path)
        elif extension in [".pdf", ".docx", ".pptx"]:
            # Use Docling for PDF, DOCX, and PPTX files
            return self._parse_with_docling(path)
        else:
            raise UnsupportedDocumentError(f"Unsupported document type: {extension}")

    def _parse_with_docling(self, path: Path) -> ParseResult:
        """
        Parse document using Docling (for PDF, DOCX, PPTX).

        Args:
            path: Path to the document file

        Returns:
            ParseResult containing the parsed content and metadata
        """
        start_time = time.time()
        try:
            # Convert document to markdown using Docling
            doc = self._converter.convert(path)

            # Handle different Docling API versions
            try:
                # Try to get text content from docling's text attribute
                markdown = doc.text
            except AttributeError:
                # Try different ways to get the text content based on Docling version
                if hasattr(doc, "get_text") and callable(getattr(doc, "get_text")):
                    markdown = doc.get_text()
                elif hasattr(doc, "body"):
                    # For newer Docling versions, try to access body content
                    markdown = str(doc.body)
                elif hasattr(doc, "text"):
                    markdown = doc.text
                else:
                    # Fallback - try to get the string representation
                    markdown = str(doc)

            # Get page count
            pages = 1
            if hasattr(doc, "pages") and doc.pages:
                pages = len(doc.pages)

            document_type = path.suffix[1:]  # Remove the dot
            parser = "docling"
            processing_time = time.time() - start_time

            # Calculate checksum
            checksum = hashlib.sha256(markdown.encode()).hexdigest()

            return ParseResult(
                markdown=markdown,
                pages=pages,
                document_type=document_type,
                parser=parser,
                processing_time=processing_time,
                checksum=checksum,
            )

        except Exception as exc:
            raise ParsingError(f"Failed to parse document: {str(exc)}") from exc
