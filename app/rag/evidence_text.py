# File: app/rag/evidence_text.py
"""Evidence text sanitisation and deduplication (TASK 028, fixed 027.1).

Pure, deterministic, stdlib-only helpers that clean investor-facing evidence.
They never invent content: they only extract the useful text already present
and remove deterministic duplicates.

Handles the representations observed in the BugBiome data room:
TextElement(...), ListItem(...), Formatting(...), RefItem(...),
ContentLayer(...), CoordOrigin(...), Cluster(...), BoundingBox(...),
DocItemLabel enums (``label=<DocItemLabel.PARAGRAPH: 'par'>``) and attribute
dumps such as ``hyperlink=None``, ``parent=...``, ``cluster=...``.

Fixes over the previous revision:
  * sentence-ending periods are preserved (only stray spaces/commas/semicolons
    are trimmed from the ends);
  * nested wrappers no longer lose their text when the inner quoted payload
    has already been unwrapped (the inner content is kept as-is).
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING, Any, List, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.rag.evidence import EvidenceItem

# Internal object names that must never reach an investor-facing memo.
_WRAPPER_NAMES = (
    "TextElement",
    "ListItem",
    "Formatting",
    "Cluster",
    "BoundingBox",
    "PdfTextCell",
    "DocItemLabel",
    "SectionHeaderItem",
    "GroupItem",
    "TableItem",
    "PictureItem",
    "KeyValueItem",
    "RefItem",
    "ContentLayer",
    "CoordOrigin",
    "PageReference",
    "ImageRef",
    "Enum",
    "dataclass",
)

# Foo(...) with no nested parens; applied repeatedly to unwrap nesting.
_WRAPPER_RE = re.compile(r"\b(?:" + "|".join(_WRAPPER_NAMES) + r")\s*\(([^()]*)\)")

# attr=value noise: values may be None/bool/number, quoted strings,
# <Enum.MEMBER: 'x'> tokens, or bare dotted identifiers.
_ATTR_RE = re.compile(
    r"\b[a-zA-Z_][\w.]*\s*=\s*"
    r"(?:None|True|False|[-+]?[\d.]+|<[^<>]*>|'[^']*'|\"[^\"]*\"|[A-Za-z_][\w.]*)"
)

# Standalone <DocItemLabel.PARAGRAPH: 'par'> style tokens.
_ENUM_TOKEN_RE = re.compile(r"<[A-Za-z_][\w.]*(?::\s*'[^']*')?\s*>")

# Bare leftover wrapper tokens or Enum members with no parens.
_BARE_TOKEN_RE = re.compile(r"\b(?:" + "|".join(_WRAPPER_NAMES) + r")\b(?:\.[A-Z_]+)?")

_QUOTED_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"")


def _unwrap_match(match: "re.Match[str]") -> str:
    """Return the quoted payload inside a wrapper's arguments.

    If the arguments contain quoted strings, those carry the real text and
    are returned joined. Otherwise (e.g. a wrapper whose inner payload was
    already unwrapped in a previous pass) the inner content is kept as-is so
    no text is lost; later passes clean any residual attribute noise.
    """
    inner = match.group(1)
    parts = [a or b for a, b in _QUOTED_RE.findall(inner)]
    if parts:
        return " ".join(parts)
    return inner


def sanitize_evidence_text(text: Any) -> str:
    """Return clean human-readable text for investor-facing evidence.

    Strips internal parser/Docling object representations and attribute
    dumps while preserving the actual source wording (including markdown
    table structure and sentence-ending punctuation). Never invents
    content: only text already present in ``text`` is kept.

    Args:
        text: Raw evidence text (may contain object representations).

    Returns:
        Cleaned text. Returns "" for None/empty/non-string input.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    cleaned = text
    # Remove <Enum.MEMBER: 'x'> tokens first so their quoted values are not
    # mistaken for real text during wrapper unwrapping.
    cleaned = _ENUM_TOKEN_RE.sub(" ", cleaned)
    for _ in range(6):  # bounded; unwraps nested wrappers inside-out
        new = _WRAPPER_RE.sub(_unwrap_match, cleaned)
        if new == cleaned:
            break
        cleaned = new
    cleaned = _ATTR_RE.sub(" ", cleaned)
    cleaned = _BARE_TOKEN_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("[", " ").replace("]", " ")
    cleaned = re.sub(r"[,;]{2,}", ",", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" ?\n ?", "\n", cleaned)  # keep line breaks (tables)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = cleaned.replace(" ,", ",")
    # Trim stray whitespace/commas/semicolons from the ends only; keep
    # sentence-ending periods.
    return cleaned.strip(" \n,;")


def evidence_fingerprint(item: Any) -> str:
    """Deterministic content fingerprint for an evidence item.

    Based on the normalised (sanitised) chunk text; falls back to the chunk
    id when no text is available. Provenance/ordering metadata is excluded so
    identical content is recognised regardless of retrieval-order fields.
    """
    raw = getattr(item, "chunk_text", None)
    if isinstance(raw, str) and raw.strip():
        normalised = re.sub(r"\s+", " ", sanitize_evidence_text(raw)).lower()
        if normalised:
            return "text:" + hashlib.sha256(normalised.encode("utf-8")).hexdigest()
    chunk_id = getattr(item, "chunk_id", None)
    return "id:" + str(chunk_id)


def dedupe_evidence_items(items: "Sequence[EvidenceItem]") -> "List[EvidenceItem]":
    """Remove duplicate evidence items, preserving order and provenance.

    Items are duplicates when their content fingerprint matches an earlier
    item. Genuinely different evidence is always kept, even from the same
    document.

    Args:
        items: Evidence items in relevance order.

    Returns:
        A new list with duplicates removed (first occurrence kept).
    """
    seen: set[str] = set()
    unique: List[EvidenceItem] = []
    for item in items:
        fingerprint = evidence_fingerprint(item)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(item)
    return unique
