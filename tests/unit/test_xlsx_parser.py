"""Unit tests for the XLSX parser.

Every fixture is a real workbook built with openpyxl inside pytest's
tmp_path: the suite is deterministic, fully isolated and never
touches -- or skips because of -- files in the repository.
"""

from datetime import datetime
from pathlib import Path

import pytest
from openpyxl import Workbook

from app.parsers.exceptions import FileNotFoundError as ParserFileNotFoundError
from app.parsers.exceptions import ParsingError, UnsupportedDocumentError
from app.parsers.xlsx_parser import ParseResult, XlsxParser


def _write_xlsx(path: Path, sheets: dict[str, list[list[object]]]) -> Path:
    """Build a real .xlsx workbook from {sheet name: rows}."""
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, rows in sheets.items():
        sheet = workbook.create_sheet(name)
        for row in rows:
            sheet.append(row)
    workbook.save(path)
    return path


@pytest.fixture()
def parser() -> XlsxParser:
    return XlsxParser()


@pytest.fixture()
def sample_xlsx(tmp_path: Path) -> Path:
    return _write_xlsx(
        tmp_path / "test.xlsx",
        {
            "Test Sheet": [
                ["Name", "Age", "City"],
                ["John", 30, "New York"],
                ["Jane", 25, "Paris"],
            ]
        },
    )


class TestValidation:
    def test_missing_file_raises(self, parser: XlsxParser) -> None:
        with pytest.raises(ParserFileNotFoundError):
            parser.parse(Path("does-not-exist.xlsx"))

    def test_directory_is_rejected(self, parser: XlsxParser, tmp_path: Path) -> None:
        with pytest.raises(ParserFileNotFoundError):
            parser.parse(tmp_path)

    def test_foreign_extension_is_rejected(
        self, parser: XlsxParser, tmp_path: Path
    ) -> None:
        notes = tmp_path / "notes.txt"
        notes.write_text("not a workbook")
        with pytest.raises(UnsupportedDocumentError):
            parser.parse(notes)

    def test_corrupt_xlsx_raises_parsing_error(
        self, parser: XlsxParser, tmp_path: Path
    ) -> None:
        corrupt = tmp_path / "corrupt.xlsx"
        corrupt.write_text("this is not a zip archive")
        with pytest.raises(ParsingError):
            parser.parse(corrupt)


class TestParsing:
    def test_result_contract(self, parser: XlsxParser, sample_xlsx: Path) -> None:
        result = parser.parse(sample_xlsx)

        assert isinstance(result, ParseResult)
        assert (result.parser, result.document_type) == ("xlsx", "xlsx")
        assert result.pages == 1
        assert result.processing_time > 0
        assert len(result.checksum) == 64
        assert "# Sheet: Test Sheet" in result.markdown
        assert "| Name | Age | City |" in result.markdown
        assert "| John | 30 | New York |" in result.markdown

    def test_checksum_is_deterministic(
        self, parser: XlsxParser, sample_xlsx: Path
    ) -> None:
        first = parser.parse(sample_xlsx)
        second = parser.parse(sample_xlsx)
        assert first.markdown == second.markdown
        assert first.checksum == second.checksum

    def test_blank_sheet_is_skipped(self, parser: XlsxParser, tmp_path: Path) -> None:
        path = _write_xlsx(
            tmp_path / "mixed.xlsx", {"Empty": [], "Data": [["H"], ["v"]]}
        )
        result = parser.parse(path)

        assert "# Sheet: Empty" not in result.markdown
        assert "# Sheet: Data" in result.markdown
        assert result.pages == 1

    def test_workbook_without_any_data(
        self, parser: XlsxParser, tmp_path: Path
    ) -> None:
        path = _write_xlsx(tmp_path / "void.xlsx", {"Empty": []})
        result = parser.parse(path)

        assert result.markdown == "# Excel File\n\nNo data found in the Excel file."
        assert result.pages == 1

    def test_blank_borders_are_trimmed(
        self, parser: XlsxParser, tmp_path: Path
    ) -> None:
        path = _write_xlsx(
            tmp_path / "padded.xlsx",
            {"Data": [["A", "B", None], [1, 2, None], [None, None, None]]},
        )
        markdown = parser.parse(path).markdown

        assert markdown.count("--- |") == 2  # exactly two columns survive
        assert "| 1 | 2 |" in markdown

    def test_markdown_hostile_cells_are_escaped(
        self, parser: XlsxParser, tmp_path: Path
    ) -> None:
        path = _write_xlsx(
            tmp_path / "tricky.xlsx",
            {"T": [["expr", "note"], ["a|b", "line1\nline2"]]},
        )
        markdown = parser.parse(path).markdown

        assert "a\\|b" in markdown
        assert "line1<br>line2" in markdown

    def test_numbers_and_dates_are_normalised(
        self, parser: XlsxParser, tmp_path: Path
    ) -> None:
        path = _write_xlsx(
            tmp_path / "types.xlsx",
            {"T": [["value"], [30.0], [datetime(2024, 1, 15, 9, 30)]]},
        )
        markdown = parser.parse(path).markdown

        assert "| 30 |" in markdown  # not "30.0"
        assert "| 2024-01-15 09:30:00 |" in markdown
