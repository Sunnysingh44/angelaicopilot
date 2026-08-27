"""Unit tests for the Task 026 Investment Analysis Orchestrator.

Verifies orchestration behaviour only: pipeline order, stage threading,
error surfacing and component boundaries. Requires no Ollama, Qdrant,
network access, GPU hardware, real documents or real embeddings - every
collaborator is replaced by a recording fake.

Run with::

    PYTHONPATH=. python -m pytest tests/unit/test_investment_analysis.py -v
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from app.services.investment_analysis import (
    AnalysisResult,
    InvestmentAnalysisService,
    PipelineStage,
    PipelineStageError,
)

RETRIEVAL = "retrieval"
INVESTOR_ANALYSIS = "investor_analysis"
RED_FLAG_ANALYSIS = "red_flag_analysis"
SCORING = "scoring"
MEMO = "memo"

EXPECTED_ORDER = [RETRIEVAL, INVESTOR_ANALYSIS, RED_FLAG_ANALYSIS, SCORING, MEMO]


def _sentinel(name: str) -> object:
    """Distinct, printable stand-in for an existing project model."""
    return type(name, (), {"__repr__": lambda self: f"<{name}>"})()


REQUEST = _sentinel("AnalysisRequest")
CONTEXT = _sentinel("RetrievedContext")
ANALYSIS = _sentinel("InvestorAnalysis")
RED_FLAGS = _sentinel("RedFlagReport")
SCORE = _sentinel("InvestmentScore")
MEMO_OBJ = _sentinel("InvestmentMemo")


class FakeRetrieval:
    """Stands in for the existing RAG service (vector store encapsulated)."""

    def __init__(self, log: list[str], error: Exception | None = None) -> None:
        self.log = log
        self.error = error
        self.calls: list[object] = []

    def retrieve(self, request: object) -> object:
        self.calls.append(request)
        self.log.append(RETRIEVAL)
        if self.error is not None:
            raise self.error
        return CONTEXT

    def __getattr__(self, name: str) -> object:
        if name.startswith("_"):
            raise AttributeError(name)
        raise AssertionError(f"orchestrator reached past the RAG interface: {name!r}")


class FakeInvestorAnalysis:
    """Stands in for the existing investor analysis component."""

    def __init__(self, log: list[str], error: Exception | None = None) -> None:
        self.log = log
        self.error = error
        self.calls: list[tuple[object, object]] = []

    def analyze(self, context: object, request: object) -> object:
        self.calls.append((context, request))
        self.log.append(INVESTOR_ANALYSIS)
        if self.error is not None:
            raise self.error
        return ANALYSIS


class FakeRedFlagAnalysis:
    """Stands in for the existing red flag analysis component."""

    def __init__(self, log: list[str], error: Exception | None = None) -> None:
        self.log = log
        self.error = error
        self.calls: list[tuple[object, object]] = []

    def detect(self, context: object, request: object) -> object:
        self.calls.append((context, request))
        self.log.append(RED_FLAG_ANALYSIS)
        if self.error is not None:
            raise self.error
        return RED_FLAGS


class FakeScoring:
    """Stands in for the existing investment scoring component."""

    def __init__(self, log: list[str], error: Exception | None = None) -> None:
        self.log = log
        self.error = error
        self.calls: list[tuple[object, object, object]] = []

    def score(self, analysis: object, red_flags: object, request: object) -> object:
        self.calls.append((analysis, red_flags, request))
        self.log.append(SCORING)
        if self.error is not None:
            raise self.error
        return SCORE


class FakeMemoBuilder:
    """Stands in for the existing Investment Memo Builder (Task 025)."""

    def __init__(self, log: list[str], error: Exception | None = None) -> None:
        self.log = log
        self.error = error
        self.calls: list[tuple[object, ...]] = []

    def build(
        self,
        request: object,
        context: object,
        analysis: object,
        red_flags: object,
        score: object,
    ) -> object:
        self.calls.append((request, context, analysis, red_flags, score))
        self.log.append(MEMO)
        if self.error is not None:
            raise self.error
        return MEMO_OBJ


class Spy:
    """Explodes if the orchestrator ever invokes or touches it."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[object] = []

    def __call__(self, *args: object, **kwargs: object) -> object:
        self.calls.append((args, kwargs))
        raise AssertionError(f"{self.name} was invoked by the orchestrator")

    def __getattr__(self, name: str) -> object:
        if name.startswith("_"):
            raise AttributeError(name)
        raise AssertionError(f"{self.name}.{name} was touched by the orchestrator")


def make_service(
    log: list[str], fail: str | None = None
) -> tuple[InvestmentAnalysisService, dict[str, Any]]:
    """Wire the orchestrator with recording fakes; optionally fail one stage."""

    def error_for(stage: str) -> Exception | None:
        return ValueError(f"boom in {stage}") if fail == stage else None

    fakes: dict[str, Any] = {
        "retrieval": FakeRetrieval(log, error_for(RETRIEVAL)),
        "investor_analysis": FakeInvestorAnalysis(log, error_for(INVESTOR_ANALYSIS)),
        "red_flag_analysis": FakeRedFlagAnalysis(log, error_for(RED_FLAG_ANALYSIS)),
        "scoring": FakeScoring(log, error_for(SCORING)),
        "memo_builder": FakeMemoBuilder(log, error_for(MEMO)),
    }
    return InvestmentAnalysisService(**fakes), fakes


def _constructor_parameters() -> set[str]:
    signature = inspect.signature(InvestmentAnalysisService.__init__)
    return set(signature.parameters) - {"self"}


def _assert_stage_failure(failing_stage: str) -> None:
    log: list[str] = []
    service, fakes = make_service(log, fail=failing_stage)

    with pytest.raises(PipelineStageError) as excinfo:
        service.analyze(REQUEST)

    error = excinfo.value
    assert error.stage is PipelineStage(failing_stage)
    assert isinstance(error.cause, ValueError)
    assert error.__cause__ is error.cause
    assert failing_stage in str(error)
    # The failing stage ran; nothing downstream ran, nothing was fabricated.
    assert log == EXPECTED_ORDER[: EXPECTED_ORDER.index(failing_stage) + 1]
    if failing_stage != MEMO:
        assert fakes["memo_builder"].calls == []


def test_01_successful_end_to_end_orchestration() -> None:
    log: list[str] = []
    service, _ = make_service(log)

    result = service.analyze_full(REQUEST)

    assert isinstance(result, AnalysisResult)
    assert log == EXPECTED_ORDER
    assert set(result.stage_durations) == set(PipelineStage)
    assert all(duration >= 0.0 for duration in result.stage_durations.values())


def test_02_investment_memo_is_created_and_returned() -> None:
    log: list[str] = []
    service, _ = make_service(log)

    memo = service.analyze(REQUEST)

    assert memo is MEMO_OBJ


def test_03_retrieval_is_called() -> None:
    log: list[str] = []
    service, fakes = make_service(log)

    service.analyze(REQUEST)

    assert fakes["retrieval"].calls == [REQUEST]


def test_04_investor_analysis_is_called() -> None:
    log: list[str] = []
    service, fakes = make_service(log)

    service.analyze(REQUEST)

    assert fakes["investor_analysis"].calls == [(CONTEXT, REQUEST)]


def test_05_red_flag_analysis_is_called() -> None:
    log: list[str] = []
    service, fakes = make_service(log)

    service.analyze(REQUEST)

    assert fakes["red_flag_analysis"].calls == [(CONTEXT, REQUEST)]


def test_06_investment_scoring_is_called() -> None:
    log: list[str] = []
    service, fakes = make_service(log)

    service.analyze(REQUEST)

    assert fakes["scoring"].calls == [(ANALYSIS, RED_FLAGS, REQUEST)]


def test_07_memo_builder_is_called() -> None:
    log: list[str] = []
    service, fakes = make_service(log)

    service.analyze(REQUEST)

    assert fakes["memo_builder"].calls == [
        (REQUEST, CONTEXT, ANALYSIS, RED_FLAGS, SCORE)
    ]


def test_08_components_run_in_the_documented_order() -> None:
    log: list[str] = []
    service, _ = make_service(log)

    service.analyze(REQUEST)

    assert log == EXPECTED_ORDER
    assert [stage.value for stage in PipelineStage.ordered()] == EXPECTED_ORDER


def test_09_stage_results_are_passed_to_the_next_stage() -> None:
    log: list[str] = []
    service, fakes = make_service(log)

    result = service.analyze_full(REQUEST)

    assert fakes["investor_analysis"].calls == [(CONTEXT, REQUEST)]
    assert fakes["scoring"].calls == [(ANALYSIS, RED_FLAGS, REQUEST)]
    assert fakes["memo_builder"].calls == [
        (REQUEST, CONTEXT, ANALYSIS, RED_FLAGS, SCORE)
    ]
    assert result.context is CONTEXT
    assert result.analysis is ANALYSIS
    assert result.red_flags is RED_FLAGS
    assert result.score is SCORE
    assert result.memo is MEMO_OBJ


def test_10_memo_is_returned_unchanged_from_the_builder() -> None:
    log: list[str] = []
    service, _ = make_service(log)

    assert service.analyze(REQUEST) is MEMO_OBJ  # identity - no copy or wrapper


def test_11_retrieval_failure_is_surfaced() -> None:
    _assert_stage_failure(RETRIEVAL)


def test_12_investor_analysis_failure_is_surfaced() -> None:
    _assert_stage_failure(INVESTOR_ANALYSIS)


def test_13_red_flag_analysis_failure_is_surfaced() -> None:
    _assert_stage_failure(RED_FLAG_ANALYSIS)


def test_14_scoring_failure_is_surfaced() -> None:
    _assert_stage_failure(SCORING)


def test_15_memo_construction_failure_is_surfaced() -> None:
    _assert_stage_failure(MEMO)


def test_16_orchestrator_does_not_invoke_document_parsing() -> None:
    parser = Spy("DocumentParser")
    log: list[str] = []
    service, _ = make_service(log)

    service.analyze(REQUEST)

    assert parser.calls == []
    assert not any("parser" in param for param in _constructor_parameters())


def test_17_orchestrator_does_not_invoke_embedding_generation() -> None:
    embedder = Spy("EmbeddingService")
    log: list[str] = []
    service, _ = make_service(log)

    service.analyze(REQUEST)

    assert embedder.calls == []
    assert not any("embed" in param for param in _constructor_parameters())


def test_18_orchestrator_does_not_touch_the_vector_store() -> None:
    log: list[str] = []
    service, fakes = make_service(log)

    service.analyze(REQUEST)  # FakeRetrieval traps any reach-through access

    assert fakes["retrieval"].calls == [REQUEST]
    params = _constructor_parameters()
    assert not any("vector" in param for param in params)
    assert not any("store" in param for param in params)


def test_19_orchestrator_does_not_recalculate_the_score() -> None:
    log: list[str] = []
    service, fakes = make_service(log)

    result = service.analyze_full(REQUEST)

    assert result.score is SCORE
    assert len(fakes["scoring"].calls) == 1
    assert fakes["memo_builder"].calls[0][4] is SCORE


def test_20_orchestrator_does_not_duplicate_red_flag_logic() -> None:
    log: list[str] = []
    service, fakes = make_service(log)

    result = service.analyze_full(REQUEST)

    assert result.red_flags is RED_FLAGS
    assert len(fakes["red_flag_analysis"].calls) == 1
    assert fakes["memo_builder"].calls[0][3] is RED_FLAGS
