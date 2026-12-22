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

DOCUMENT_TYPE_BY_EXTENSION = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
}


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
        # Handle different file types
        if extension == ".xlsx":
            # XLSX files go through the dedicated parser; wrap its result in
            # this module's canonical ParseResult so downstream validation
            # (app.core.metadata.extract_metadata) sees one consistent type.
            result = self._xlsx_parser.parse(path)
            return ParseResult(
                markdown=result.markdown,
                pages=result.pages,
                document_type=result.document_type,
                parser=result.parser,
                processing_time=result.processing_time,
                checksum=result.checksum,
            )
        elif extension in [".pdf", ".docx", ".pptx"]:
            # Use Docling for PDF, DOCX, and PPTX files
            return self._parse_with_docling(path)
        else:
            raise UnsupportedDocumentError(f"Unsupported document type: {extension}")

    def _parse_with_docling(self, path: Path) -> ParseResult:
        """
        Parse document using Docling (for PDF, DOCX, and PPTX).

        Args:
            path: Path to the document file

        Returns:
            ParseResult containing the parsed content and metadata

        Raises:
            ParsingError: If Docling fails to convert the document.
        """
        start_time = time.time()
        try:
            conversion = self._converter.convert(str(path))
            # Docling's documented export. This is the ONLY supported way to
            # obtain Markdown from the document model; serialising the model
            # with str()/repr() leaks internal object representations
            # (TextElement/RefItem/ContentLayer/...) into the evidence
            # pipeline. (TASK 028)
            markdown = conversion.document.export_to_markdown()
        except Exception as exc:  # pragma: no cover - docling failure path
            raise ParsingError(
                f"Docling conversion failed for {path.name}: {exc}"
            ) from exc

        if not isinstance(markdown, str) or not markdown.strip():
            raise ParsingError(f"Docling produced no text for {path.name}")

        processing_time = time.time() - start_time
        pages = len(getattr(conversion, "pages", []) or []) or 1
        document_type = DOCUMENT_TYPE_BY_EXTENSION.get(
            path.suffix.lower(), path.suffix.lower().lstrip(".")
        )
        checksum = hashlib.sha256(markdown.encode("utf-8")).hexdigest()

        return ParseResult(
            markdown=markdown,
            pages=pages,
            document_type=document_type,
            parser="docling",
            processing_time=processing_time,
            checksum=checksum,
        )
