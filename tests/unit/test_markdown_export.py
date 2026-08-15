"""
Unit tests for the markdown export functionality.
"""

import pytest

from app.core.markdown_export import export_markdown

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


def assert_exported(result_path, original, markdown, output_root, parts):
    """Assert location, extension, and written content in one go."""
    assert result_path.exists()
    assert result_path.suffix == ".md"
    assert result_path.name == f"{original.stem}.md"
    assert result_path.parent == output_root.resolve().joinpath(*parts)
    assert result_path.read_text(encoding="utf-8") == markdown


def test_basic_export(make_document):
    """Test basic markdown export functionality."""
    markdown = "# Test Document\n\nThis is a test."
    original, output_root = make_document("CompanyA", "Pitch Deck.pdf")

    result = export_markdown(markdown, original, output_root)

    assert_exported(result, original, markdown, output_root, ["CompanyA"])


@pytest.mark.parametrize(
    ("company", "source_name", "expected_name"),
    [
        ("CompanyB", "Financial Model.docx", "Financial Model.md"),
        ("SomeCompany", "Report_v2.1.pdf", "Report_v2.1.md"),
    ],
)
def test_filename_becomes_md(make_document, company, source_name, expected_name):
    """Extension swaps to .md; stem, dots, and spaces survive."""
    original, output_root = make_document(company, source_name)

    result = export_markdown(DEFAULT_CONTENT, original, output_root)

    assert result.name == expected_name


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
