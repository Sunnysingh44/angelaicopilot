"""End-to-end Investment Analysis Orchestrator (Task 026).

WHAT THIS MODULE DOES
    ``InvestmentAnalysisService`` coordinates the existing analysis
    components for an already-processed company data room in one
    explicit, testable pipeline::

        RAG context retrieval
            -> investor analysis
            -> red flag analysis
            -> investment scoring
            -> investment memo

    All collaborators are injected through the constructor, so unit
    tests can substitute fakes without Ollama, Qdrant, documents,
    embeddings, network or filesystem access.

WHAT THIS MODULE DOES NOT DO
    - document parsing, chunking or embedding generation
    - vector store access (retrieval is delegated to the existing RAG
      service, which encapsulates the vector store)
    - retrieval algorithms, analysis heuristics, red flag rules,
      scoring mathematics or prompt construction
    - UI, REST/CLI entry points, exports, scheduling, persistence or
      any new database / vector store / model implementation

COORDINATED SERVICES (constructor-injected)
    - retrieval service           RAG / evidence gathering
    - investor analysis service   thesis + dimension analysis
    - red flag analysis service   risk rule pack
    - investment scoring service  weighted score + penalties
    - investment memo builder     InvestmentMemo assembly (Task 025)

PRIMARY OUTPUT
    The existing ``InvestmentMemo`` object produced by the memo
    builder, returned unchanged by
    :meth:`InvestmentAnalysisService.analyze`.
    :meth:`InvestmentAnalysisService.analyze_full` additionally exposes
    every intermediate stage result and per-stage timings for
    diagnostics.

ERROR HANDLING
    A failing stage raises :class:`PipelineStageError` carrying the
    failed stage and the original exception as ``__cause__``. Failures
    are never swallowed and no partial results are fabricated: once a
    mandatory stage fails, no downstream stage runs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:  # pragma: no cover - typing only
    # Existing project models (Tasks 001-025). Adjust this import if
    # the repository lays its models out differently.
    from app.models import (
        AnalysisRequest,
        InvestmentMemo,
        InvestmentScore,
        InvestorAnalysis,
        RedFlagReport,
        RetrievedContext,
    )

try:  # Existing project exception convention.
    from app.core.exceptions import ServiceError
except ImportError:  # pragma: no cover - fallback if convention differs

    class ServiceError(Exception):
        """Fallback service error base when the convention is absent."""


class PipelineStage(Enum):
    """The fixed, ordered stages of the orchestration pipeline."""

    RETRIEVAL = "retrieval"
    INVESTOR_ANALYSIS = "investor_analysis"
    RED_FLAG_ANALYSIS = "red_flag_analysis"
    SCORING = "scoring"
    MEMO = "memo"

    @classmethod
    def ordered(cls) -> tuple[PipelineStage, ...]:
        """Pipeline order exactly as executed by the orchestrator."""
        return (
            cls.RETRIEVAL,
            cls.INVESTOR_ANALYSIS,
            cls.RED_FLAG_ANALYSIS,
            cls.SCORING,
            cls.MEMO,
        )


class PipelineStageError(ServiceError):
    """A pipeline stage failed; carries the stage and original cause."""

    def __init__(self, stage: PipelineStage, cause: BaseException) -> None:
        super().__init__(f"Pipeline stage '{stage.value}' failed: {cause}")
        self.stage = stage
        self.cause = cause


class RetrievalService(Protocol):
    """Existing RAG/retrieval interface (encapsulates the vector store)."""

    def retrieve(self, request: AnalysisRequest) -> RetrievedContext:
        """Return the retrieved evidence/context for ``request``."""
        ...


class InvestorAnalysisProtocol(Protocol):
    """Existing investor analysis component."""

    def analyze(
        self, context: RetrievedContext, request: AnalysisRequest
    ) -> InvestorAnalysis:
        """Run the existing investor analysis over retrieved context."""
        ...


class RedFlagAnalysisProtocol(Protocol):
    """Existing red flag analysis component."""

    def detect(
        self, context: RetrievedContext, request: AnalysisRequest
    ) -> RedFlagReport:
        """Run the existing red flag rule pack over retrieved context."""
        ...


class ScoringProtocol(Protocol):
    """Existing investment scoring component."""

    def score(
        self,
        analysis: InvestorAnalysis,
        red_flags: RedFlagReport,
        request: AnalysisRequest,
    ) -> InvestmentScore:
        """Compute the investment score (never recomputed elsewhere)."""
        ...


class MemoBuilderProtocol(Protocol):
    """Existing Investment Memo Builder (Task 025)."""

    def build(
        self,
        request: AnalysisRequest,
        context: RetrievedContext,
        analysis: InvestorAnalysis,
        red_flags: RedFlagReport,
        score: InvestmentScore,
    ) -> InvestmentMemo:
        """Assemble the existing InvestmentMemo object."""
        ...


@dataclass(frozen=True)
class AnalysisResult:
    """Diagnostic view of one orchestration run."""

    request: AnalysisRequest
    context: RetrievedContext
    analysis: InvestorAnalysis
    red_flags: RedFlagReport
    score: InvestmentScore
    memo: InvestmentMemo
    stage_durations: dict[PipelineStage, float] = field(default_factory=dict)


class InvestmentAnalysisService:
    """End-to-end orchestrator for analysing a processed data room.

    See the module docstring for scope. The service owns no business
    logic: every stage is delegated to an injected collaborator and the
    stage outputs are threaded, unchanged, into the next stage.
    """

    def __init__(
        self,
        retrieval: RetrievalService,
        investor_analysis: InvestorAnalysisProtocol,
        red_flag_analysis: RedFlagAnalysisProtocol,
        scoring: ScoringProtocol,
        memo_builder: MemoBuilderProtocol,
    ) -> None:
        self._retrieval = retrieval
        self._investor_analysis = investor_analysis
        self._red_flag_analysis = red_flag_analysis
        self._scoring = scoring
        self._memo_builder = memo_builder

    def analyze(self, request: AnalysisRequest) -> InvestmentMemo:
        """Run the full pipeline and return the InvestmentMemo unchanged."""
        return self.analyze_full(request).memo

    def analyze_full(self, request: AnalysisRequest) -> AnalysisResult:
        """Run the full pipeline, exposing intermediate stage results."""
        durations: dict[PipelineStage, float] = {}

        context = self._run_stage(
            PipelineStage.RETRIEVAL,
            durations,
            self._retrieval.retrieve,
            request,
        )
        analysis = self._run_stage(
            PipelineStage.INVESTOR_ANALYSIS,
            durations,
            self._investor_analysis.analyze,
            context,
            request,
        )
        red_flags = self._run_stage(
            PipelineStage.RED_FLAG_ANALYSIS,
            durations,
            self._red_flag_analysis.detect,
            context,
            request,
        )
        score = self._run_stage(
            PipelineStage.SCORING,
            durations,
            self._scoring.score,
            analysis,
            red_flags,
            request,
        )
        memo = self._run_stage(
            PipelineStage.MEMO,
            durations,
            self._memo_builder.build,
            request,
            context,
            analysis,
            red_flags,
            score,
        )

        return AnalysisResult(
            request=request,
            context=context,
            analysis=analysis,
            red_flags=red_flags,
            score=score,
            memo=memo,
            stage_durations=durations,
        )

    @staticmethod
    def _run_stage(
        stage: PipelineStage,
        durations: dict[PipelineStage, float],
        call: Callable[..., Any],
        *args: Any,
    ) -> Any:
        """Execute one stage, annotating any failure with stage context."""
        started = time.perf_counter()
        try:
            result = call(*args)
        except Exception as exc:  # re-raised with context, never swallowed
            raise PipelineStageError(stage, exc) from exc
        durations[stage] = time.perf_counter() - started
        return result
