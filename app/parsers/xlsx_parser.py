"""Parser for Excel (.xlsx) files.

Every worksheet is converted into a GitHub-flavoured Markdown table.
Rows are streamed with 'iter_rows' -- the only access pattern
openpyxl's read-only mode supports -- empty borders are trimmed, cell
content is escaped for Markdown and the workbook handle is always
released, even when parsing fails.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Sequence

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from app.parsers.exceptions import FileNotFoundError as ParserFileNotFoundError
from app.parsers.exceptions import ParsingError, UnsupportedDocumentError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSION = ".xlsx"
PARSER_NAME = "xlsx"
DOCUMENT_TYPE = "xlsx"
_NO_DATA_MARKDOWN = "# Excel File\n\nNo data found in the Excel file."


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Immutable result of parsing one document."""

    markdown: str
    pages: int  # sheets that actually contained data
    document_type: str
    parser: str
    processing_time: float  # seconds, measured with time.perf_counter()
    checksum: str  # sha256 hex digest of the markdown payload


class XlsxParser:
    """Stateless parser for Excel (.xlsx) files."""

    def parse(self, path: Path) -> ParseResult:
        """Parse *path* into a ParseResult.

        Raises:
            ParserFileNotFoundError: path is missing or not a regular file.
            UnsupportedDocumentError: extension is not '.xlsx'.
            ParsingError: the file cannot be read as an Excel workbook.
        """
        self._validate(path)
        started = time.perf_counter()

        try:
            markdown, pages = self._workbook_to_markdown(path)
        except InvalidFileException as exc:
            raise ParsingError(f"Invalid Excel file: {exc}") from exc
        except ParsingError:
            raise
        except Exception as exc:
            logger.exception("Failed to parse Excel file %s", path)
            raise ParsingError(f"Failed to parse Excel file: {exc}") from exc

        return ParseResult(
            markdown=markdown,
            pages=pages,
            document_type=DOCUMENT_TYPE,
            parser=PARSER_NAME,
            processing_time=time.perf_counter() - started,
            checksum=hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
        )

    # ------------------------------------------------------------- public

    @staticmethod
    def _validate(path: Path) -> None:
        """Reject missing paths, directories and foreign extensions."""
        if not path.exists() or not path.is_file():
            raise ParserFileNotFoundError(f"Document not found: {path}")
        if path.suffix.lower() != SUPPORTED_EXTENSION:
            raise UnsupportedDocumentError(
                f"Unsupported document type: {path.suffix.lower()}"
            )

    @staticmethod
    def _workbook_to_markdown(path: Path) -> tuple[str, int]:
        """Render every non-empty sheet; always close the workbook."""
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sections: list[str] = []
            for name in workbook.sheetnames:
                table = XlsxParser._sheet_to_table(workbook[name])
                if table is not None:
                    sections.append(f"# Sheet: {name}\n\n{table}")
        finally:
            workbook.close()  # read_only keeps the zip handle open

        if not sections:
            return _NO_DATA_MARKDOWN, 1
        return "\n\n".join(sections), len(sections)

    @staticmethod
    def _sheet_to_table(sheet) -> str | None:
        """Markdown table for one sheet, or None when it is blank."""
        rows = [
            [XlsxParser._format_cell(value) for value in row]
            for row in sheet.iter_rows(
                values_only=True
            )  # streamed, O(1) memory per row
        ]
        rows = XlsxParser._trim(rows)
        return XlsxParser._render_table(rows) if rows else None

    # ---------------------------------------------------------- internals

    @staticmethod
    def _trim(rows: list[list[str]]) -> list[list[str]]:
        """Drop blank rows and shrink columns to the real data width."""
        rows = [row for row in rows if any(cell.strip() for cell in row)]
        if not rows:
            return []
        width = max(len(row) for row in rows)
        rows = [row + [""] * (width - len(row)) for row in rows]
        while width and all(not row[width - 1].strip() for row in rows):
            width -= 1
        return [row[:width] for row in rows]

    @staticmethod
    def _format_cell(value: object) -> str:
        """Normalise a raw cell value into a Markdown-safe string."""
        if value is None:
            return ""
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, datetime):
            return value.isoformat(sep=" ")
        if isinstance(value, date):
            return value.isoformat()
        text = str(value)
        return text.replace("|", "\\|").replace("\n", "<br>")

    @staticmethod
    def _render_table(rows: Sequence[Sequence[str]]) -> str:
        """Join already-normalised rows into a GFM table (no padding)."""
        header, *body = rows
        lines = ["| " + " | ".join(header) + " |"]
        lines.append("| " + " | ".join("---" for _ in header) + " |")
        lines.extend("| " + " | ".join(row) + " |" for row in body)
        return "\n".join(lines)
