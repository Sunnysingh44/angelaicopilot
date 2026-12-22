"""Unit tests for evidence sanitisation and deduplication (TASK 028).

Deterministic, stdlib-only. No Ollama, Qdrant, network or filesystem.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.rag.evidence_text import (
    dedupe_evidence_items,
    evidence_fingerprint,
    sanitize_evidence_text,
)

# Internal representations that must never reach an investor-facing memo.
FORBIDDEN_TOKENS = (
    "TextElement(",
    "ListItem(",
    "Formatting(",
    "Cluster(",
    "BoundingBox(",
    "PdfTextCell(",
    "DocItemLabel.",
    "hyperlink=None",
)


def _item(text, chunk_id="c1", filename="doc.pdf", **extra):
    return SimpleNamespace(
        chunk_text=text,
        chunk_id=chunk_id,
        filename=filename,
        page=extra.get("page"),
        sheet=extra.get("sheet"),
        section=extra.get("section"),
    )


def test_wrapped_text_element_yields_clean_text():
    raw = "TextElement('BugBiome is seeking funding for a microbial solution.')"
    cleaned = sanitize_evidence_text(raw)
    assert "BugBiome is seeking funding for a microbial solution." in cleaned
    for token in FORBIDDEN_TOKENS:
        assert token not in cleaned


def test_attribute_dump_noise_is_removed():
    raw = (
        "ListItem('Develops a sustainable microbial insecticide.') "
        "hyperlink=None prov=PageNumber(page=2) score=0.98"
    )
    cleaned = sanitize_evidence_text(raw)
    assert "Develops a sustainable microbial insecticide." in cleaned
    assert "hyperlink=None" not in cleaned
    assert "score=0.98" not in cleaned


def test_nested_reprs_are_unwrapped():
    raw = "Cluster(TextElement('In collaboration with the John Innes Centre.'))"
    cleaned = sanitize_evidence_text(raw)
    assert "In collaboration with the John Innes Centre." in cleaned
    assert "Cluster(" not in cleaned
    assert "TextElement(" not in cleaned


def test_plain_text_is_preserved_verbatim():
    raw = "Revenue grew to 1.9m with two pilot offtake agreements."
    assert sanitize_evidence_text(raw) == raw


def test_empty_and_non_string_input_return_empty():
    assert sanitize_evidence_text(None) == ""
    assert sanitize_evidence_text("") == ""
    assert sanitize_evidence_text("   ") == ""
    assert sanitize_evidence_text(123) == ""


def test_identical_evidence_is_deduplicated():
    a = _item("The company has a strong IP portfolio.", chunk_id="c1")
    b = _item("The company has a strong IP portfolio.", chunk_id="c2")  # same text
    unique = dedupe_evidence_items([a, b])
    assert len(unique) == 1
    assert unique[0] is a  # first occurrence kept


def test_whitespace_normalised_duplicates_are_deduplicated():
    a = _item("Funding will   extend the cash runway.")
    b = _item("Funding will extend the cash runway.  ")
    assert len(dedupe_evidence_items([a, b])) == 1


def test_genuinely_different_evidence_is_preserved():
    a = _item("The company has a strong IP portfolio.")
    b = _item("Management forecasts 310% growth by FY27.")
    unique = dedupe_evidence_items([a, b])
    assert len(unique) == 2


def test_same_document_different_content_is_preserved():
    a = _item("LOI from TopCo for 1,200 tonnes.", filename="loi.docx")
    b = _item("Support letter from United Oilseeds.", filename="loi.docx")
    assert len(dedupe_evidence_items([a, b])) == 2


def test_provenance_survives_deduplication():
    a = _item("Key fact.", chunk_id="x1", filename="a.pdf", page="3")
    unique = dedupe_evidence_items([a, _item("Key fact.", chunk_id="x2")])
    assert unique[0].chunk_id == "x1"
    assert unique[0].filename == "a.pdf"
    assert unique[0].page == "3"


def test_fingerprint_is_deterministic_and_content_based():
    a = _item("Same content here.")
    b = _item("Same   content here.")  # whitespace differs
    assert evidence_fingerprint(a) == evidence_fingerprint(b)
    assert evidence_fingerprint(_item("Different.")).startswith("text:")


def test_fingerprint_falls_back_to_chunk_id_without_text():
    item = _item("", chunk_id="abc")
    assert evidence_fingerprint(item) == "id:abc"


def test_refitem_contentlayer_coordorigin_are_removed():
    raw = (
        "RefItem(cref=ContentLayer(name='body')) CoordOrigin(x0=0.1, y0=0.2) "
        "BugBiome has established commercial relationships."
    )
    cleaned = sanitize_evidence_text(raw)
    assert "BugBiome has established commercial relationships." in cleaned
    for token in ("RefItem(", "ContentLayer(", "CoordOrigin("):
        assert token not in cleaned


def test_enum_and_attribute_dumps_are_removed():
    raw = (
        "TextElement(text='We believe this proposal has potential.', "
        "label=<DocItemLabel.PARAGRAPH: 'par'>, hyperlink=None, parent=..., "
        "cluster=Cluster(l=0.2))"
    )
    cleaned = sanitize_evidence_text(raw)
    assert "We believe this proposal has potential." in cleaned
    for token in (
        "label=<",
        "hyperlink=None",
        "parent=...",
        "cluster=",
        "<DocItemLabel",
    ):
        assert token not in cleaned


def test_markdown_table_content_is_preserved():
    raw = "| Metric | FY25 |\n| --- | --- |\n| Revenue | 1.9m |"
    cleaned = sanitize_evidence_text(raw)
    assert "Revenue" in cleaned and "1.9m" in cleaned and "|" in cleaned


def test_plain_string_unchanged():
    raw = "BugBiome, in collaboration with the John Innes Centre, is seeking funding."
    assert sanitize_evidence_text(raw) == raw
