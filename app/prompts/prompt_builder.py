"""Task 021 - Evidence-grounded prompt construction layer.

Combines:
    user question + Task 019 evidence package -> evidence-grounded prompt

The result is a frozen PromptConstructionResult whose system_prompt and
user_prompt are ready for the Task 020 Ollama interface.

This module:
- constructs prompts only;
- does not call Ollama;
- does not perform retrieval;
- does not summarise, reorder, deduplicate or otherwise modify evidence;
- does not perform investment analysis of any kind.

Evidence schema (Task 019, confirmed via ``dataclasses.fields``):
    chunk_text, chunk_id, document_checksum, filename, source_path,
    document_type, company, page, section, sheet, chunk_index, score,
    metadata

Each semantic role resolves through a candidate tuple (first non-empty
value wins), so a future field rename is a one-line change here rather
than a rewrite.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from app.rag.evidence import EvidenceItem

# Evidence text -> the verbatim chunk.
CONTENT_KEYS: Tuple[str, ...] = (
    "chunk_text",
    "content",
    "text",
)

# Source document filename.
FILENAME_KEYS: Tuple[str, ...] = (
    "filename",
    "source_filename",
    "file_name",
    "name",
)

# Worksheet / tab name (spreadsheet sources).
SHEET_KEYS: Tuple[str, ...] = (
    "sheet",
    "source_sheet",
    "sheet_name",
    "tab",
)

# Deterministic chunk identifier.
CHUNK_KEYS: Tuple[str, ...] = (
    "chunk_id",
    "chunk_index",
    "id",
)

# Page number (paginated sources).
PAGE_KEYS: Tuple[str, ...] = (
    "page",
    "page_number",
)

# Section / heading (structured sources).
SECTION_KEYS: Tuple[str, ...] = (
    "section",
    "heading",
)


@dataclass(frozen=True)
class PromptConstructionResult:
    """A prompt ready for the Task 020 Ollama interface.

    Attributes:
        system_prompt: Grounding instructions (system message).
        user_prompt: Question + evidence + generation constraints.
    """

    system_prompt: str
    user_prompt: str


SYSTEM_PROMPT = (
    "You are an evidence-grounded research assistant. "
    "The supplied evidence is authoritative for this question. "
    "Answer using only the supplied evidence. "
    "Never invent, assume or import facts that are not present in it. "
    "If the evidence does not support an answer, state explicitly that "
    "the supplied documents do not contain sufficient information. "
    "Clearly separate what the evidence states from any inference you draw, "
    "and label inferences as such. "
    "Preserve uncertainty: do not strengthen weak evidence into firm claims. "
    "Refer to the source metadata (filename, sheet, page, section, chunk) "
    "when citing evidence."
)

USER_TEMPLATE = (
    "USER QUESTION\n"
    "-------------\n"
    "{question}\n"
    "\n"
    "SUPPLIED EVIDENCE\n"
    "-----------------\n"
    "{evidence}\n"
    "\n"
    "INSTRUCTIONS\n"
    "------------\n"
    "Use only the supplied evidence to answer the question above. "
    "Do not invent facts or assume information that is not present. "
    "If the evidence is insufficient, say so explicitly."
)

EMPTY_EVIDENCE_PLACEHOLDER = (
    "No evidence was retrieved for this question. "
    "State that the supplied documents contain insufficient information "
    "to answer it."
)


def extract_content(item: EvidenceItem) -> str:
    """Return the item's evidence text verbatim. Never stripped or edited."""
    value = _first_present(item, CONTENT_KEYS)
    return "" if value is None else str(value)


def format_source_line(item: EvidenceItem) -> Optional[str]:
    """Render available source metadata as one traceability line.

    Example:
        Source: Model.xlsx | Sheet: Revenue | Page: 2 | Section: A | Chunk: c-4

    Returns None when no source metadata is present.
    """
    filename = _first_present(item, FILENAME_KEYS)
    sheet = _first_present(item, SHEET_KEYS)
    page = _first_present(item, PAGE_KEYS)
    section = _first_present(item, SECTION_KEYS)
    chunk = _first_present(item, CHUNK_KEYS)

    parts: List[str] = []
    if filename is not None:
        parts.append(f"Source: {filename}")
    if sheet is not None:
        parts.append(f"Sheet: {sheet}")
    if page is not None:
        parts.append(f"Page: {page}")
    if section is not None:
        parts.append(f"Section: {section}")
    if chunk is not None:
        parts.append(f"Chunk: {chunk}")

    return " | ".join(parts) if parts else None


def construct_evidence_grounding_prompt(
    user_question: str,
    evidence_package: Sequence[EvidenceItem],
) -> PromptConstructionResult:
    """Build an evidence-grounded prompt for the Task 020 Ollama interface.

    Args:
        user_question: The user's question, preserved verbatim.
        evidence_package: Evidence items assembled by Task 019, in the
            order Task 019 supplied them. Not re-retrieved, reordered,
            deduplicated or modified.

    Returns:
        A frozen PromptConstructionResult with system_prompt and
        user_prompt ready to hand to Task 020.

    Raises:
        ValueError: If user_question is not a usable string, or
            evidence_package is None.
    """
    if not isinstance(user_question, str) or not user_question.strip():
        raise ValueError("user_question must be a non-empty string")
    if evidence_package is None:
        raise ValueError("evidence_package must not be None")

    return PromptConstructionResult(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_TEMPLATE.format(
            question=user_question,
            evidence=_format_evidence(list(evidence_package)),
        ),
    )


def _format_evidence(items: List[EvidenceItem]) -> str:
    """Format the evidence package. Order and text are preserved exactly."""
    if not items:
        return EMPTY_EVIDENCE_PLACEHOLDER

    blocks: List[str] = []
    for index, item in enumerate(items, start=1):
        lines = [f"--- Evidence {index} ---"]
        source_line = format_source_line(item)
        if source_line is not None:
            lines.append(source_line)
        lines.append(extract_content(item))
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def _first_present(item: EvidenceItem, keys: Tuple[str, ...]) -> Optional[str]:
    """Return the first non-empty value among candidate attribute names."""
    for key in keys:
        value = getattr(item, key, None)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return value
    return None
