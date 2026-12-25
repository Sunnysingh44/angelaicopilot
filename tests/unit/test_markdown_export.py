"""
Unit tests for the markdown export functionality.
"""

import re
from pathlib import Path

import pytest

from app.core.markdown_export import export_markdown, write_markdown

DEFAULT_CONTENT = "# Test\n\nContent."


@pytest.fixture
def make_document(tmp_path):
    """Create a source document and return (original_path, output_root)."""

    def _make(company=None, filename="Document.pdf", content=DEFAULT_CONTENT):
        source = tmp_path / company / filename if company else tmp_path / filename
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(content, encoding="utf-8")
        output_root = tmp_path / "exports"
        return source, output_root

    return _make


def is_export_of(name, source_name):
    """True for '<source name>.<16 hex characters>.md'."""
    return bool(re.fullmatch(re.escape(source_name) + r"\.[0-9a-f]{16}\.md", name))


def assert_exported(result_path, original, markdown, output_root, parts):
    """Assert location, extension, and written content in one go."""
    assert result_path.exists()
    assert result_path.suffix == ".md"
    assert is_export_of(result_path.name, original.name)
    assert result_path.parent == output_root.resolve().joinpath(*parts)
    assert result_path.read_text(encoding="utf-8") == markdown


def test_basic_export(make_document):
    """Test basic markdown export functionality."""
    markdown = "# Test Document\n\nThis is a test."
    original, output_root = make_document("CompanyA", "Pitch Deck.pdf")

    result = export_markdown(markdown, original, output_root)

    assert_exported(result, original, markdown, output_root, ["CompanyA"])


@pytest.mark.parametrize(
    ("company", "source_name"),
    [
        ("CompanyB", "Financial Model.docx"),
        ("SomeCompany", "Report_v2.1.pdf"),
    ],
)
def test_filename_becomes_md(make_document, company, source_name):
    """Extension, dots, and spaces survive; a path hash and .md are added."""
    original, output_root = make_document(company, source_name)

    result = export_markdown(DEFAULT_CONTENT, original, output_root)

    assert is_export_of(result.name, source_name)


@pytest.mark.parametrize("company", ["CompanyA", None])
def test_same_stem_different_extensions_do_not_collide(make_document, company):
    """A PDF and a DOCX sharing a stem each keep their own export."""
    pdf, output_root = make_document(company, "deck.pdf")
    docx, _ = make_document(company, "deck.docx")

    pdf_export = export_markdown("# From PDF", pdf, output_root)
    docx_export = export_markdown("# From DOCX", docx, output_root)

    assert pdf_export != docx_export
    assert pdf_export.read_text(encoding="utf-8") == "# From PDF"
    assert docx_export.read_text(encoding="utf-8") == "# From DOCX"


def test_same_mirrored_folder_does_not_collide(tmp_path):
    """project/Acme and project/data/Acme mirror alike but stay separate."""
    project = tmp_path / "project"
    output_root = project / "data" / "markdown"
    first = project / "Acme" / "deck.pdf"
    second = project / "data" / "Acme" / "deck.pdf"

    first_export = export_markdown("# First", first, output_root)
    second_export = export_markdown("# Second", second, output_root)

    assert first_export.parent == second_export.parent == output_root / "Acme"
    assert first_export != second_export
    assert first_export.read_text(encoding="utf-8") == "# First"
    assert second_export.read_text(encoding="utf-8") == "# Second"


def test_utf8_content_preserved(make_document):
    """Test that UTF-8 content survives the round trip."""
    original, output_root = make_document("Company", "Test.pdf")

    result = export_markdown(
        "# Test\n\nCafé résumé naïve — 中文 🚀", original, output_root
    )

    assert result.read_text(encoding="utf-8") == "# Test\n\nCafé résumé naïve — 中文 🚀"


def test_output_directory_created(make_document):
    """Test that output directories are automatically created."""
    original, output_root = make_document("NewCompany")
    assert not (output_root / "NewCompany").exists()

    result = export_markdown(DEFAULT_CONTENT, original, output_root)

    assert result.exists()
    assert (output_root / "NewCompany").exists()


def test_re_export_replaces_and_is_idempotent(make_document):
    """Re-exporting the same content is a no-op; new content replaces the file."""
    original, output_root = make_document("Company")

    first = export_markdown("# New Content", original, output_root)
    again = export_markdown("# New Content", original, output_root)
    assert first == again

    updated = export_markdown("# Updated Content", original, output_root)
    assert updated == first
    assert first.read_text(encoding="utf-8") == "# Updated Content"


@pytest.mark.parametrize(
    ("markdown", "message"),
    [
        pytest.param("", "Markdown content cannot be empty", id="empty"),
        pytest.param(
            "   \n\n  ",
            "Markdown content cannot contain only whitespace",
            id="whitespace",
        ),
    ],
)
def test_blank_markdown_rejected(make_document, markdown, message):
    """Empty or whitespace-only markdown raises ValueError."""
    original, output_root = make_document("Company")

    with pytest.raises(ValueError, match=message):
        export_markdown(markdown, original, output_root)


def test_original_document_untouched(make_document):
    """The source document still exists, byte-for-byte, after export."""
    original, output_root = make_document("Company")
    before = original.read_bytes()

    export_markdown(DEFAULT_CONTENT, original, output_root)

    assert original.exists()
    assert original.read_bytes() == before


def test_nested_company_directory(make_document):
    """Nested source structure is mirrored under the export root."""
    original, output_root = make_document("CompanyA/SubCompany")

    result = export_markdown(DEFAULT_CONTENT, original, output_root)

    assert_exported(
        result, original, DEFAULT_CONTENT, output_root, ["CompanyA", "SubCompany"]
    )


def test_unknown_company_directory(make_document):
    """A source file with no company directory lands in 'Unknown Company'."""
    original, output_root = make_document(company=None)

    result = export_markdown(DEFAULT_CONTENT, original, output_root)

    assert result.exists()
    assert result.parent.name == "Unknown Company"


@pytest.mark.parametrize("filename", ["notes.md", "investment_memo.md"])
def test_markdown_sources_do_not_collide(tmp_path, filename):
    """No source name is exempt from the path hash."""
    output_root = tmp_path / "data" / "markdown"

    first = export_markdown("# 1", tmp_path / "Acme" / filename, output_root)
    second = export_markdown("# 2", tmp_path / "data" / "Acme" / filename, output_root)

    assert first != second
    assert is_export_of(first.name, filename)
    assert is_export_of(second.name, filename)
    assert first.read_text(encoding="utf-8") == "# 1"
    assert second.read_text(encoding="utf-8") == "# 2"


def test_path_form_does_not_change_the_name(tmp_path, monkeypatch):
    """Relative, dotted and absolute paths to one source give one export."""
    monkeypatch.chdir(tmp_path)
    output_root = tmp_path / "data" / "markdown"
    forms = [
        "Acme/deck.pdf",
        "data/../Acme/./deck.pdf",
        tmp_path / "Acme" / "deck.pdf",
    ]

    results = {export_markdown("# x", Path(form), output_root) for form in forms}

    assert len(results) == 1


@pytest.mark.parametrize("character", ["a", "é"])
def test_long_filenames_are_shortened_and_stay_distinct(tmp_path, character):
    """Names over the limit are trimmed; the hash keeps them apart."""
    stem = character * (240 // len(character.encode()))
    output_root = tmp_path / "exports"

    first = export_markdown("# 1", tmp_path / "Acme" / f"{stem}1.pdf", output_root)
    second = export_markdown("# 2", tmp_path / "Acme" / f"{stem}2.pdf", output_root)

    assert first != second
    assert len(first.name.encode()) <= 255
    assert re.search(r"\.pdf\.[0-9a-f]{16}\.md$", first.name)


def test_longest_extension_that_fits_is_exported(tmp_path):
    """One stem character, the extension and the hash fill exactly 255 bytes."""
    suffix = "." + "x" * 233

    result = export_markdown("# x", tmp_path / f"ab{suffix}", tmp_path / "exports")

    assert len(result.name.encode()) == 255
    assert result.name.startswith(f"a{suffix}.")


@pytest.mark.parametrize("length", [234, 250])
def test_extension_too_long_is_rejected(tmp_path, length):
    """A clear error is raised before anything is written."""
    output_root = tmp_path / "exports"
    source = tmp_path / ("a." + "x" * length)

    with pytest.raises(ValueError, match="extension is too long"):
        export_markdown("# x", source, output_root)

    assert not output_root.exists()


def test_write_markdown_uses_the_given_file(tmp_path):
    """The destination is used as is and replaced on the next write."""
    target = tmp_path / "Acme" / "investment_memo.md"

    write_markdown("# Old", target)
    result = write_markdown("# New", target)

    assert result == target
    assert target.read_text(encoding="utf-8") == "# New"


@pytest.mark.parametrize("markdown", ["", "  \n "])
def test_write_markdown_rejects_blank_content(tmp_path, markdown):
    """Blank content raises before anything is created."""
    target = tmp_path / "Acme" / "investment_memo.md"

    with pytest.raises(ValueError, match="Markdown content"):
        write_markdown(markdown, target)

    assert not target.parent.exists()


def test_same_named_data_rooms_keep_separate_memos(tmp_path, monkeypatch):
    """clients/Acme and archive/Acme each keep their own memo."""
    from scripts import analyse_data_room as runner

    monkeypatch.setattr(runner, "render_memo_markdown", lambda memo: memo)
    monkeypatch.chdir(tmp_path)
    export_root = tmp_path / "data" / "exports"
    clients = tmp_path / "clients" / "Acme"
    archive = tmp_path / "archive" / "Acme"

    first = runner.export_investment_memo("# Clients", clients, export_root)
    second = runner.export_investment_memo("# Archive", archive, export_root)

    assert first != second
    assert first.read_text(encoding="utf-8") == "# Clients"
    assert second.read_text(encoding="utf-8") == "# Archive"
    for memo_file in (first, second):
        assert memo_file.name == "investment_memo.md"
        assert memo_file.parent.parent == export_root / "Acme"

    forms = [Path("clients/Acme"), clients, Path("archive/../clients/Acme")]
    for form in forms:
        assert runner.memo_output_path(form, export_root) == first
        assert runner.export_investment_memo("# Updated", form, export_root) == first
    assert first.read_text(encoding="utf-8") == "# Updated"
    assert second.read_text(encoding="utf-8") == "# Archive"
