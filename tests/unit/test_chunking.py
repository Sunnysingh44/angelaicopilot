# File: tests/test_chunking.py
"""Behavioral test suite for the document chunking component.
Principles
----------
1. Assert behavior through the public API -- Chunker.chunk() -- first.
   A parser rule is pinned directly only when no public call can
   observe it (and the test says so).
2. Every guarantee in the module docstring owns a test class, so a red
   test names the broken guarantee: losslessness, size bounds, overlap,
   table safety, determinism, provenance.
3. Shared objects live in fixtures; one-varying-input cases are
   parametrized, never copy-pasted.
Run:  PYTHONPATH=. python -m pytest tests/unit/test_chunking.py -v
"""

from __future__ import annotations

import dataclasses
import hashlib
import re

import pytest

from app.core.metadata import DocumentMetadata
from app.rag.chunking import Chunker

TARGET = 400
OVERLAP = 80
CEILING = TARGET + OVERLAP + 1  # overlap rides on top of the budget
HEX64 = re.compile(r"^[0-9a-f]{64}$")
# ---------------------------------------------------------------- fixtures
# The real DocumentMetadata schema declares NINE required fields: the
# three provenance fields plus extension, size_bytes, pages, parser,
# processed, processing_time. Build it through one schema-aware factory
# so the suite survives future field changes instead of erroring in
# every test at fixture time (see finding T-11).
_METADATA_DEFAULTS = {
    "checksum": hashlib.sha256(b"fixture-doc").hexdigest(),
    "filename": "fixture.md",
    "document_type": "markdown",
    "extension": ".md",
    "size_bytes": 11,
    "pages": 1,
    "parser": "markdown",
    "processed": True,
    "processing_time": 0.0,
}


def make_metadata(**overrides) -> DocumentMetadata:
    """Fill every required field the real DocumentMetadata declares."""
    kwargs = {**_METADATA_DEFAULTS, **overrides}
    try:
        names = {f.name for f in dataclasses.fields(DocumentMetadata)}
        kwargs = {k: v for k, v in kwargs.items() if k in names}
    except TypeError:
        pass  # not a dataclass: let the constructor bind the full set
    return DocumentMetadata(**kwargs)


@pytest.fixture()
def metadata() -> DocumentMetadata:
    """One provenance object for the whole suite."""
    return make_metadata()


@pytest.fixture()
def chunker() -> Chunker:
    return Chunker(target_size=TARGET, overlap=OVERLAP)


FENCE = chr(96) * 3  # three backticks, kept off the source line
LONG_DOC = (
    "# Overview\n\n"
    "Intro paragraph with enough text to matter.\n\n"
    "| Metric | FY24 |\n| --- | --- |\n| ARR | $1.9M |\n| NRR | 124% |\n\n"
    "## Deep dive\n\n"
    + "".join(
        f"Diligence finding {i}: the signal held under review.\n" for i in range(60)
    )
    + "\n"
    + FENCE
    + "python\n# comment shaped like a heading\nprint('ok')\n"
    + FENCE
    + "\n\n"
    "Closing note."
)
WIDE_TABLE = (
    "# Ledger\n\n"
    "| Account | Q1 | Q2 | Q3 | Q4 |\n"
    "| --- | --- | --- | --- | --- |\n"
    + "".join(
        f"| acct-{i:03d} | {i} | {i * 2} | {i * 3} | {i * 4} |\n" for i in range(40)
    )
    + "\nAfter the table."
)


# ----------------------------------------------------------- configuration
class TestConfiguration:
    def test_constructor_exposes_settings(self):
        c = Chunker(target_size=1000, overlap=100)
        assert (c.target_size, c.overlap) == (1000, 100)

    @pytest.mark.parametrize(
        ("size", "overlap"),
        [(0, 0), (-8, 4), (100, 100), (100, 400)],
        ids=["zero-size", "negative-size", "overlap==size", "overlap>size"],
    )
    def test_invalid_settings_are_rejected(self, size, overlap):
        with pytest.raises(ValueError):
            Chunker(target_size=size, overlap=overlap)


# ------------------------------------------------------------ losslessness
class TestLosslessness:
    def test_every_content_line_survives(self, chunker, metadata):
        chunks = chunker.chunk(LONG_DOC, metadata)
        corpus = "\n".join(c.content for c in chunks)
        missing = [
            ln
            for ln in LONG_DOC.splitlines()
            if ln.strip() and ln.strip() not in corpus
        ]
        assert not missing, f"chunker lost lines: {missing[:3]}"

    def test_offsets_are_valid_source_spans(self, chunker, metadata):
        n = len(LONG_DOC)
        for c in chunker.chunk(LONG_DOC, metadata):
            assert 0 <= c.start_offset < c.end_offset <= n

    def test_span_tail_agrees_with_content(self, chunker, metadata):
        for c in chunker.chunk(LONG_DOC, metadata):
            span = LONG_DOC[c.start_offset : c.end_offset]
            assert span.strip(), "chunk span is empty"
            # Blank lines are section separators, not content: the chunk
            # renders its sections compactly. Compare tails with
            # whitespace normalized so the invariant is about the text,
            # not about the inter-section glue.
            norm_span = " ".join(span.split())
            norm_content = " ".join(c.content.split())
            assert norm_span.endswith(norm_content[-48:]), (
                f"chunk {c.chunk_index} content tail does not match its "
                f"source span [{c.start_offset}:{c.end_offset}]"
            )


# ------------------------------------------------------------- size bounds
class TestSizeBounds:
    def test_no_chunk_exceeds_the_ceiling(self, chunker, metadata):
        for doc in (LONG_DOC, WIDE_TABLE):
            bad = [
                len(c.content)
                for c in chunker.chunk(doc, metadata)
                if len(c.content) > CEILING
            ]
            assert not bad, f"chunks of size {bad} exceed ceiling={CEILING}"

    def test_single_oversized_line_hard_wraps_without_loss(self, metadata):
        c = Chunker(target_size=50, overlap=5)
        chunks = c.chunk("x" * 300, metadata)
        assert len(chunks) > 1
        assert all(len(ch.content) <= 50 + 5 + 1 for ch in chunks)
        # overlap repeats characters; it must never lose any
        assert sum(len(ch.content) for ch in chunks) >= 300


# ----------------------------------------------------------------- overlap
def shared_edge(a: str, b: str, limit: int = 200) -> int:
    """Longest k such that a ends and b begins with the same k chars."""
    for k in range(min(len(a), len(b), limit), 0, -1):
        if a[-k:] == b[:k]:
            return k
    return 0


class TestOverlap:
    def test_adjacent_chunks_share_the_overlap(self, chunker, metadata):
        chunks = chunker.chunk(LONG_DOC, metadata)
        assert len(chunks) > 3
        for prev, nxt in zip(chunks, chunks[1:]):
            assert shared_edge(prev.content, nxt.content) >= 12, (
                f"chunk {nxt.chunk_index} shares no overlap with chunk "
                f"{prev.chunk_index} -- carry the word-snapped tail of each "
                "flushed chunk into the next one, INCLUDING across "
                "oversized-section seams (findings C-02/C-03)"
            )


# ------------------------------------------------------------ table safety
class TestTableSafety:
    HEADER = "| Account | Q1 | Q2 | Q3 | Q4 |"

    def test_table_is_split_at_row_boundaries_only(self, chunker, metadata):
        for c in chunker.chunk(WIDE_TABLE, metadata):
            for ln in c.content.splitlines():
                if ln.lstrip().startswith("|"):
                    assert ln.rstrip().endswith("|"), f"row torn mid-line: {ln!r}"

    def test_every_table_piece_repeats_the_header(self, chunker, metadata):
        # A table PIECE is a chunk that still contains the delimiter
        # row. That distinguishes the real pieces of a split table from
        # a prose chunk that merely carries a couple of row lines in
        # its overlap tail -- the "After the table." bin does, and it
        # must NOT repeat the header, because it is not a table piece.
        chunks = chunker.chunk(WIDE_TABLE, metadata)
        delim = "| --- | --- | --- | --- | --- |"
        pieces = [c for c in chunks if delim in c.content]
        assert len(pieces) > 1, "fixture must force the table to split"
        bad = [c.chunk_index for c in pieces if self.HEADER not in c.content]
        assert not bad, (
            f"table piece(s) {bad} do not repeat the header row -- "
            "every piece of a split table must repeat lines[:2] "
            "(finding H-03)"
        )

    def test_short_table_stays_in_one_chunk(self, metadata):
        doc = "# T\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n"
        chunks = Chunker(target_size=400, overlap=40).chunk(doc, metadata)
        assert sum("| A | B |" in c.content for c in chunks) == 1


# ------------------------------------------------------------- determinism
class TestDeterminism:
    def test_same_input_same_chunks_and_ids(self, metadata):
        a = Chunker(target_size=TARGET, overlap=OVERLAP).chunk(LONG_DOC, metadata)
        b = Chunker(target_size=TARGET, overlap=OVERLAP).chunk(LONG_DOC, metadata)
        assert [(c.chunk_id, c.chunk_index, c.content) for c in a] == [
            (c.chunk_id, c.chunk_index, c.content) for c in b
        ]

    def test_ids_are_wellformed_and_unique(self, chunker, metadata):
        ids = [c.chunk_id for c in chunker.chunk(LONG_DOC, metadata)]
        assert all(HEX64.fullmatch(i) for i in ids)
        assert len(set(ids)) == len(ids)

    def test_ids_are_content_addressed(self, metadata):
        # The two docs differ from character zero, so chunk 0 of each
        # carries different text under the SAME checksum and index.
        c = Chunker(target_size=TARGET, overlap=OVERLAP)
        a = c.chunk("alpha " * 90, metadata)
        b = c.chunk("beta " * 90, metadata)
        assert a[0].content != b[0].content, "fixture: first chunks must differ"
        assert a[0].chunk_id != b[0].chunk_id, (
            "chunk 0 kept its id although its content changed -- the id is "
            "derived from (checksum, index) only; hash the content into the "
            "id or edits will poison cached embeddings (finding M-02)"
        )


# ------------------------------------------------------ provenance/context
class TestProvenanceAndContext:
    def test_metadata_is_carried_onto_every_chunk(self, chunker, metadata):
        for c in chunker.chunk(LONG_DOC, metadata):
            assert c.document_checksum == metadata.checksum
            assert c.filename == metadata.filename
            assert c.document_type == metadata.document_type

    def test_section_context_is_the_heading_title_only(self, chunker, metadata):
        chunks = chunker.chunk("# Alpha\n\nbody one\n\n## Beta\n\nbody two", metadata)
        assert {c.section for c in chunks} <= {"Alpha", "Beta"}

    def test_indices_run_contiguously_from_zero(self, chunker, metadata):
        chunks = chunker.chunk(LONG_DOC, metadata)
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


# ----------------------------------------------------------- parser edges
class TestParserEdges:
    @pytest.mark.parametrize(
        ("doc", "expected"),
        [
            ("# Title\n\nbody", {"Title"}),
            ("## Sub\n\nbody", {"Sub"}),
            ("#NoSpace\n\nbody", {None}),
            ("####### Seven hashes\n\nbody", {None}),
        ],
        ids=["h1", "h2", "missing-space", "seven-hashes"],
    )
    def test_heading_shapes(self, doc, expected, metadata):
        chunks = Chunker(target_size=400, overlap=40).chunk(doc, metadata)
        assert {c.section for c in chunks} == expected

    def test_code_fence_contents_are_never_reinterpreted(self, chunker, metadata):
        doc = (
            "# Guide\n\nbefore\n\n" + FENCE + "python\n"
            "# looks like a heading\n"
            "| looks | like | a | table |\n" + FENCE + "\n\nafter"
        )
        chunks = chunker.chunk(doc, metadata)
        assert all(c.section in {"Guide", None} for c in chunks)
        corpus = "\n".join(c.content for c in chunks)
        assert "# looks like a heading" in corpus
        assert "| looks | like | a | table |" in corpus

    def test_unclosed_fence_is_not_fatal(self, metadata):
        doc = "# G\n\n" + FENCE + "python\nprint('never closed')\n"
        chunks = Chunker(target_size=400, overlap=40).chunk(doc, metadata)
        assert any("never closed" in c.content for c in chunks)


# --------------------------------------------------------- degenerate input
class TestDegenerateInput:
    @pytest.mark.parametrize(
        "doc",
        ["", "   \n\n\t\n", "\n\n\n"],
        ids=["empty", "whitespace", "newlines"],
    )
    def test_no_content_yields_no_chunks(self, doc, metadata):
        assert Chunker(target_size=400, overlap=40).chunk(doc, metadata) == []
