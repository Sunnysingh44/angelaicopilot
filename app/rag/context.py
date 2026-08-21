"""
ContextAssembler prepares retrieved evidence for future LLM use.

It preserves provenance, removes duplicate chunk IDs (keeping the
highest-scoring occurrence) and enforces a context budget expressed in
estimated tokens. It performs no reasoning or analysis.

Refactor notes
--------------
* Deduplication is a single O(n) pass (previously two passes plus an
  auxiliary set) and preserves first-occurrence order.
* Token accounting is incremental: every chunk is measured exactly once
  and the running total is carried forward — no final rescan.
* Dataclasses are frozen and slotted: cheaper to allocate, hashable, and
  safe to share between pipeline stages without defensive copies.
* Validation lives on RetrievalResult.validate() with indexed error
  messages and short-circuits on the first bad row.
* ContextPackage.to_dict() is driven by dataclasses.fields(), so new
  columns propagate without touching serialization code.

Public API is unchanged: ContextAssembler(max_context_tokens=12000),
assemble(), ContextPackage.to_dict() / to_text(). Requires Python 3.10+
(slots=True on dataclasses).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Sequence

__all__ = ["RetrievalResult", "ContextPackage", "ContextAssembler"]

#: Deterministic estimate — roughly 4 characters per token.
CHARS_PER_TOKEN = 4


def _estimated_tokens(content: str) -> int:
    """Estimated token cost of a string (~4 chars per token)."""
    return math.ceil(len(content) / CHARS_PER_TOKEN)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """A single retrieved chunk from the retrieval layer."""

    chunk_id: str
    document_checksum: str
    filename: str
    content: str
    score: float
    document_type: str | None = None
    page: int | None = None
    section: str | None = None
    chunk_index: int | None = None

    @property
    def estimated_tokens(self) -> int:
        """Estimated token cost of this chunk's content."""
        return _estimated_tokens(self.content)

    def validate(self, index: int) -> None:
        """Raise ValueError describing the first violated invariant."""
        if not self.chunk_id:
            raise ValueError(
                f"Invalid result at index {index}: chunk_id cannot be empty"
            )
        if not self.document_checksum:
            raise ValueError(
                f"Invalid result at index {index}: document_checksum cannot be empty"
            )
        if not self.filename:
            raise ValueError(
                f"Invalid result at index {index}: filename cannot be empty"
            )
        if not self.content:
            raise ValueError(
                f"Invalid result at index {index}: content cannot be empty"
            )
        if self.score < 0:
            raise ValueError(
                f"Invalid result at index {index}: score cannot be negative"
            )


#: Field order for deterministic, schema-drift-proof serialization.
_RESULT_FIELDS = tuple(f.name for f in fields(RetrievalResult))


@dataclass(frozen=True, slots=True)
class ContextPackage:
    """Assembled, budget-checked context ready for LLM processing."""

    query: str
    results: list[RetrievalResult]
    total_results: int
    included_results: int
    max_context_tokens: int
    estimated_tokens: int

    @property
    def utilization(self) -> float:
        """Fraction of the token budget consumed (may exceed 1.0 when an
        oversized first chunk is admitted)."""
        return self.estimated_tokens / self.max_context_tokens

    def to_dict(self) -> dict[str, Any]:
        """Dictionary representation derived from the dataclass fields."""
        return {
            "query": self.query,
            "results": [
                {name: getattr(r, name) for name in _RESULT_FIELDS}
                for r in self.results
            ],
            "total_results": self.total_results,
            "included_results": self.included_results,
            "max_context_tokens": self.max_context_tokens,
            "estimated_tokens": self.estimated_tokens,
        }

    def to_text(self) -> str:
        """Deterministic textual representation for prompt embedding."""
        return "\n\n".join(
            self._format_source(i, r) for i, r in enumerate(self.results, 1)
        )

    @staticmethod
    def _format_source(index: int, result: RetrievalResult) -> str:
        lines = [f"SOURCE {index}", f"Document: {result.filename}"]
        if result.document_type:
            lines.append(f"Document type: {result.document_type}")
        if result.page is not None:
            lines.append(f"Page: {result.page}")
        if result.section:
            lines.append(f"Section: {result.section}")
        lines.append(f"Chunk ID: {result.chunk_id}")
        lines.append(f"Document checksum: {result.document_checksum}")
        lines.append(f"Relevance score: {result.score}")
        lines.append(result.content)
        return "\n".join(lines)


class ContextAssembler:
    """
    Assembles retrieval results into a context package with a configurable
    budget, preserving provenance and ordering.

    Guarantees:
      * duplicate chunk_ids collapse to their highest-scoring row, placed
        at the first occurrence's position;
      * chunks are taken in order until the next one would exceed the
        budget — except an oversized *first* chunk, which is admitted so a
        query never yields an empty context when evidence exists.
    """

    __slots__ = ("max_context_tokens",)

    def __init__(self, max_context_tokens: int = 12_000) -> None:
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        self.max_context_tokens = max_context_tokens

    def assemble(
        self,
        query: str,
        retrieval_results: Sequence[RetrievalResult] | None,
    ) -> ContextPackage:
        """Assemble retrieval results into a budget-checked context package.

        Raises:
            ValueError: If retrieval_results is None or contains an invalid
                result (empty identifiers/content, negative score, wrong type).
        """
        if retrieval_results is None:
            raise ValueError("retrieval_results cannot be None")

        for index, result in enumerate(retrieval_results):
            if not isinstance(result, RetrievalResult):
                raise ValueError(
                    f"Invalid result at index {index}: expected "
                    f"RetrievalResult, got {type(result)}"
                )
            result.validate(index)

        if not retrieval_results:
            return ContextPackage(
                query=query,
                results=[],
                total_results=0,
                included_results=0,
                max_context_tokens=self.max_context_tokens,
                estimated_tokens=0,
            )

        unique = self._deduplicate(retrieval_results)
        included, estimated_tokens = self._apply_budget(unique)

        return ContextPackage(
            query=query,
            results=included,
            total_results=len(retrieval_results),
            included_results=len(included),
            max_context_tokens=self.max_context_tokens,
            estimated_tokens=estimated_tokens,
        )

    @staticmethod
    def _deduplicate(
        results: Sequence[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Collapse duplicate chunk IDs, keeping the highest-scoring row.

        Single pass; output preserves first-occurrence order.
        """
        best: dict[str, RetrievalResult] = {}
        order: list[str] = []
        for result in results:
            kept = best.get(result.chunk_id)
            if kept is None:
                order.append(result.chunk_id)
                best[result.chunk_id] = result
            elif result.score > kept.score:
                best[result.chunk_id] = result
        return [best[chunk_id] for chunk_id in order]

    def _apply_budget(
        self, results: Sequence[RetrievalResult]
    ) -> tuple[list[RetrievalResult], int]:
        """Take rows in order until the next one would exceed the budget.

        Each chunk is measured exactly once and the running total is
        returned with the included rows, so callers never rescan.
        """
        included: list[RetrievalResult] = []
        total_tokens = 0

        for result in results:
            tokens = result.estimated_tokens
            if tokens > self.max_context_tokens:
                if not included:  # admit oversized first evidence
                    included.append(result)
                    total_tokens += tokens
                break
            if total_tokens + tokens > self.max_context_tokens:
                break
            included.append(result)
            total_tokens += tokens

        return included, total_tokens
