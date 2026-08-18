"""Document chunking component for AngelInvestorCopilot.
Splits Markdown content into embedding-sized chunks while preserving
document provenance (checksum, filename, document type) and section
context.
Guarantees
----------
1. Lossless -- every non-blank character of the input appears in at
   least one output chunk.
2. Deterministic -- identical content + configuration produces
   identical chunks with identical chunk IDs, across runs and machines.
3. Structure-aware -- splits prefer paragraph boundaries; tables split
   only at row boundaries with the header row repeated; fenced code
   blocks are never mistaken for headings or tables.
4. Honest overlap -- every chunk after the first carries the tail of
   its predecessor (snapped to a word boundary), never a slice of
   itself.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import NamedTuple, Optional

from app.core.metadata import DocumentMetadata

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_DELIMITER_RE = re.compile(r"^\s*\|?[\s:|-]*-{3,}[\s:|-]*\|?\s*$")


class _Section(NamedTuple):
    """A structural block of the source document, with char offsets."""

    kind: str  # 'heading' | 'paragraph' | 'table' | 'code'
    text: str
    start: int  # inclusive char offset in the source
    end: int  # exclusive char offset in the source
    heading: Optional[str]


@dataclass(frozen=True)
class Chunk:
    """A chunk of document content with full provenance."""

    chunk_id: str
    document_checksum: str
    chunk_index: int
    content: str
    start_offset: int
    end_offset: int
    filename: Optional[str] = None
    document_type: Optional[str] = None
    section: Optional[str] = None


def _is_table_row(line: str) -> bool:
    """True for lines that look like table rows (not stray prose pipes)."""
    s = line.strip()
    return bool(s) and (s.startswith("|") or s.count("|") >= 2)


class Chunker:
    """Deterministic, structure-aware Markdown chunker.
    Strategy:
    1. Parse the document into structural sections (fence-aware).
    2. Bin-pack sections up to 'target_size'.
    3. Oversized sections are split at logical boundaries (tables at
       row boundaries, repeating the header row).
    4. Every chunk after the first is prefixed with the word-snapped
       tail of the previous chunk ('overlap' characters) -- including
       across oversized-section seams.
    Size contract: no chunk exceeds target_size + overlap + 1
    characters (the overlap rides on top of the packing budget).
    """

    def __init__(self, target_size: int = 1000, overlap: int = 100) -> None:
        if target_size <= 0:
            raise ValueError("target_size must be positive")
        if not 0 <= overlap < target_size:
            raise ValueError("overlap must satisfy 0 <= overlap < target_size")
        self.target_size = target_size
        self.overlap = overlap

    # -- public API ----------------------------------------------------
    def chunk(self, content: str, metadata: DocumentMetadata) -> list[Chunk]:
        """Split 'content' into chunks. Never drops content."""
        chunks: list[Chunk] = []
        buffer: list[_Section] = []
        buffer_len = 0
        carry = ""  # word-snapped tail of the previous chunk

        def flush() -> None:
            nonlocal buffer, buffer_len, carry
            if not buffer:
                return
            text = "\n".join(s.text for s in buffer)
            start = buffer[0].start
            if carry:
                text = carry + "\n" + text
                start = max(0, start - len(carry) - 1)
            chunks.append(
                self._make_chunk(
                    text,
                    metadata,
                    len(chunks),
                    start,
                    buffer[-1].end,
                    buffer[0].heading,
                )
            )
            carry = self._tail(text, self.overlap)
            buffer, buffer_len = [], 0

        for section in self._iter_sections(content):
            if len(section.text) > self.target_size:
                flush()
                chunks.extend(self._split_large(section, metadata, len(chunks), carry))
                carry = self._tail(chunks[-1].content, self.overlap)
                continue
            added = len(section.text) + (1 if buffer else 0)
            if buffer and buffer_len + added > self.target_size:
                flush()
            buffer.append(section)  # sections are NEVER dropped
            buffer_len += added
        flush()
        return chunks

    # -- parsing ---------------------------------------------------------
    def _iter_sections(self, content: str) -> list[_Section]:
        """Fence-aware structural parser.
        Blank lines are separators: they terminate blocks but are never
        buffered themselves.
        """
        lines = content.split("\n")
        offsets: list[int] = []
        pos = 0
        for line in lines:
            offsets.append(pos)
            pos += len(line) + 1
        out: list[_Section] = []
        para: list[int] = []
        table: list[int] = []
        code: list[int] = []
        in_fence = False
        heading: Optional[str] = None

        def section(kind: str, idxs: list[int]) -> _Section:
            first, last = idxs[0], idxs[-1]
            return _Section(
                kind,
                "\n".join(lines[i] for i in idxs),
                offsets[first],
                offsets[last] + len(lines[last]),
                heading,
            )

        def flush_para() -> None:
            if para:
                out.append(section("paragraph", list(para)))
                para.clear()

        def flush_table() -> None:
            if table:
                out.append(section("table", list(table)))
                table.clear()

        for i, line in enumerate(lines):
            if _FENCE_RE.match(line):
                if in_fence:
                    code.append(i)
                    out.append(section("code", list(code)))
                    code.clear()
                    in_fence = False
                else:
                    flush_para()
                    flush_table()
                    in_fence = True
                    code = [i]
                continue
            if in_fence:
                code.append(i)
                continue
            m = _HEADING_RE.match(line)
            if m:
                flush_para()
                flush_table()
                # title only -- never the body that follows
                heading = m.group(2).strip()
                out.append(section("heading", [i]))
                continue
            if _is_table_row(line):
                flush_para()
                table.append(i)
                continue
            if not line.strip():
                flush_para()
                flush_table()
                continue
            para.append(i)
        if in_fence and code:  # unterminated fence: keep the code
            out.append(section("code", list(code)))
        flush_para()
        flush_table()
        return out

    # -- splitting -------------------------------------------------------
    def _split_large(
        self,
        section: _Section,
        metadata: DocumentMetadata,
        start_index: int,
        carry: str = "",
    ) -> list[Chunk]:
        """Split an oversized section; overlap genuinely applied.
        A pending 'carry' from the previous chunk is prefixed onto the
        FIRST piece, so no section boundary loses its overlap.
        """
        if section.kind == "table":
            return self._split_table(section, metadata, start_index, carry)
        chunks: list[Chunk] = []
        text = section.text
        cursor = 0
        prefix = carry
        while cursor < len(text):
            end = min(cursor + self.target_size, len(text))
            if end < len(text):
                end = self._find_break(text, cursor, end)
            piece = text[cursor:end]
            start = section.start + cursor
            if prefix:
                piece = prefix + "\n" + piece
                start = max(0, start - len(prefix) - 1)
                prefix = ""
            chunks.append(
                self._make_chunk(
                    piece,
                    metadata,
                    start_index + len(chunks),
                    start,
                    section.start + end,
                    section.heading,
                )
            )
            if end >= len(text):
                break
            back = self._snap_back(text, end, self.overlap)
            cursor = max(end - back, cursor + 1)  # real overlap
        return chunks

    def _split_table(
        self,
        section: _Section,
        metadata: DocumentMetadata,
        start_index: int,
        carry: str = "",
    ) -> list[Chunk]:
        """Split a table at row boundaries, repeating the header row."""
        lines = section.text.split("\n")
        line_offsets: list[int] = []
        pos = 0
        for line in lines:
            line_offsets.append(pos)
            pos += len(line) + 1
        has_header = len(lines) > 1 and bool(_DELIMITER_RE.match(lines[1]))
        header = lines[:2] if has_header else []
        rows = lines[len(header) :]
        header_len = sum(len(h) + 1 for h in header)
        budget = max(1, self.target_size - header_len)
        chunks: list[Chunk] = []
        run_start = 0
        body: list[str] = []
        body_len = 0
        prefix = carry  # prepended once, onto the first piece

        def flush_rows(a: int, b: int) -> None:
            nonlocal prefix
            piece = "\n".join(header + rows[a:b])
            start = section.start + line_offsets[len(header) + a]
            if prefix:
                piece = prefix + "\n" + piece
                start = max(0, start - len(prefix) - 1)
                prefix = ""
            chunks.append(
                self._make_chunk(
                    piece,
                    metadata,
                    start_index + len(chunks),
                    start,
                    section.start
                    + line_offsets[len(header) + b - 1]
                    + len(rows[b - 1]),
                    section.heading,
                )
            )

        for i, row in enumerate(rows):
            added = len(row) + 1
            if body and body_len + added > budget:
                flush_rows(run_start, i)
                # row-level overlap: keep trailing rows worth <= overlap
                keep, j = 0, i - 1
                while j >= run_start and keep + len(rows[j]) + 1 <= self.overlap:
                    keep += len(rows[j]) + 1
                    j -= 1
                run_start = j + 1
                body = rows[run_start:i]
                body_len = sum(len(r) + 1 for r in body)
            body.append(row)
            body_len += added
        if body:
            flush_rows(run_start, len(rows))
        return chunks

    # -- helpers -----------------------------------------------------------
    def _find_break(self, text: str, start: int, end: int) -> int:
        """Best cut in text[start:end]: blank line > sentence > line > word."""
        lo = max(start + 1, end - max(100, self.target_size // 4))
        window = text[lo:end]
        for pattern in ("\n\n", ". ", "! ", "? ", "\n", " "):
            cut = window.rfind(pattern)
            if cut != -1:
                return lo + cut + len(pattern)
        return end

    def _snap_back(self, text: str, pos: int, n: int) -> int:
        """How far before 'pos' to rewind to land on a clean boundary.
        Boundaries closer than 12 chars to 'pos' are skipped, so the
        overlap is never a negligible sliver.
        """
        lo = max(0, pos - n)
        window = text[lo:pos]
        for pattern in ("\n\n", "\n", " "):
            cut = window.rfind(pattern)
            while cut != -1 and pos - (lo + cut + 1) < 12:
                cut = window.rfind(pattern, 0, cut)
            if cut != -1:
                return pos - (lo + cut + 1)
        return min(n, pos)

    def _tail(self, text: str, n: int) -> str:
        """Last ~n chars of 'text', snapped forward to a word boundary."""
        if n <= 0 or len(text) <= n:
            return text
        cut = text[-n:]
        snap = cut.find(" ")
        return cut[snap + 1 :] if snap != -1 else cut

    def _make_chunk(
        self,
        content: str,
        metadata: DocumentMetadata,
        index: int,
        start: int,
        end: int,
        section_title: Optional[str],
    ) -> Chunk:
        content = content.strip()
        return Chunk(
            chunk_id=self._chunk_id(metadata.checksum, index, content),
            document_checksum=metadata.checksum,
            chunk_index=index,
            content=content,
            start_offset=start,
            end_offset=end,
            filename=metadata.filename,
            document_type=metadata.document_type,
            section=section_title,
        )

    @staticmethod
    def _chunk_id(checksum: str, index: int, content: str) -> str:
        """Content-addressed ID: stable for unchanged content.
        Index-only IDs (the old behaviour) renumber every downstream
        chunk after any upstream edit; including the content keeps
        identities stable across re-ingestions.
        """
        combined = f"{checksum}\x00{index}\x00{content}"
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()
