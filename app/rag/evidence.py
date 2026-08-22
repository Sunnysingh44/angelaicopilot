# File: app/rag/evidence.py

"""
Evidence Assembly Service for AngelInvestorCopilot.

This service takes retrieval results from Task 018 and converts them into a
clean, structured, traceable evidence package that will be supplied to the
local LLM.

The evidence package preserves complete traceability back to the original
documents while maintaining the original relevance ordering from the retriever.

The evidence assembler does not perform LLM summarisation, cleaning, or
interpretation. Its sole responsibility is to organize retrieved chunks into a
structured format with full source traceability for subsequent LLM consumption.
"""

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union


@dataclass(frozen=True)
class EvidenceItem:
    """Represents a single piece of evidence from a retrieved document chunk."""

    # Core evidence information
    chunk_text: str
    chunk_id: Optional[str]
    document_checksum: Optional[str]

    # Source information for traceability
    filename: Optional[str]
    source_path: Optional[str] = None
    document_type: Optional[str] = None
    company: Optional[str] = None
    page: Optional[str] = None
    section: Optional[str] = None
    sheet: Optional[str] = None
    chunk_index: Optional[int] = None

    # Retrieval metadata
    score: Optional[float] = None

    # Additional metadata that may be available
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class EvidencePackage:
    """Represents a complete evidence package assembled from retrieval results."""

    items: List[EvidenceItem]

    def __post_init__(self):
        """Ensure items are properly initialized."""
        if self.items is None:
            self.items = []

    def to_llm_prompt_format(self) -> str:
        """
        Convert the evidence package to a clean text representation suitable
        for insertion into an LLM prompt.

        Returns:
            str: Formatted evidence text for LLM consumption
        """
        if not self.items:
            return "No relevant evidence found."

        formatted_evidence = []
        for i, item in enumerate(self.items, 1):
            evidence_lines = []
            evidence_lines.append(f"EVIDENCE {i}")

            # Source information - at least one should be present.
            source_info = item.filename or item.source_path or "unknown"
            evidence_lines.append(f"Source: {source_info}")

            if item.document_type:
                evidence_lines.append(f"Document type: {item.document_type}")

            if item.page:
                evidence_lines.append(f"Page: {item.page}")

            if item.sheet:
                evidence_lines.append(f"Sheet: {item.sheet}")

            if item.section:
                evidence_lines.append(f"Section: {item.section}")

            if item.chunk_id:
                evidence_lines.append(f"Chunk ID: {item.chunk_id}")

            if item.company:
                evidence_lines.append(f"Company: {item.company}")

            if item.score is not None:
                evidence_lines.append(f"Relevance: {item.score:.2f}")

            # Content
            evidence_lines.append("Content:")
            evidence_lines.append(item.chunk_text)
            evidence_lines.append("")  # Empty line for separation

            formatted_evidence.append("\n".join(evidence_lines))

        return "\n".join(formatted_evidence)


def _extract_evidence_item_from_dict(result: Dict[str, Any]) -> EvidenceItem:
    """Extract an evidence item from a dictionary-based retrieval result."""
    # Defensive copy so later mutation of the source metadata can't leak in.
    metadata = result.get("metadata")
    if metadata is not None:
        metadata = copy.deepcopy(metadata)

    return EvidenceItem(
        chunk_text=result.get("chunk_text", ""),
        chunk_id=result.get("chunk_id"),
        document_checksum=result.get("document_checksum"),
        filename=result.get("filename"),
        source_path=result.get("source_path"),
        document_type=result.get("document_type"),
        company=result.get("company"),
        page=result.get("page"),
        section=result.get("section"),
        sheet=result.get("sheet"),
        chunk_index=result.get("chunk_index"),
        score=result.get("score"),
        metadata=metadata,
    )


def assemble_evidence(
    retrieval_results: List[Union[Dict[str, Any], EvidenceItem]],
) -> EvidencePackage:
    """
    Assemble evidence from retrieval results into a structured evidence package.

    Args:
        retrieval_results: List of dictionaries or EvidenceItems containing
            retrieved chunk data.

    Returns:
        EvidencePackage: Structured evidence package preserving traceability.

    Raises:
        ValueError: If a dictionary result is missing the required chunk_text.
        TypeError: If a result is neither a dict nor an EvidenceItem.

    Note:
        Preserves the original relevance ordering from the retriever and
        maintains complete traceability back to the original documents. It does
        not perform any LLM operations, summarization, or reordering.
    """
    if not retrieval_results:
        return EvidencePackage(items=[])

    evidence_items = []
    for result in retrieval_results:
        if isinstance(result, dict):
            if "chunk_text" not in result:
                raise ValueError(
                    f"Invalid retrieval result: missing 'chunk_text' - {result}"
                )
            evidence_item = _extract_evidence_item_from_dict(result)
        elif isinstance(result, EvidenceItem):
            evidence_item = result
        else:
            raise TypeError(
                f"Unsupported retrieval result type: {type(result).__name__}"
            )

        evidence_items.append(evidence_item)

    return EvidencePackage(items=evidence_items)
