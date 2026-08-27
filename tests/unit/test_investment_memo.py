"""Unit tests for the Investment Memo Builder (Task 025).

Covers the 29 checks specified for the task: construction, preservation
of every upstream output, recommendation bands and boundaries, partial
results, Markdown content/omissions/provenance/determinism, the
orchestration boundary (no parsing, embeddings, vector search, scoring
or LLM calls) and invalid-input handling.

Runs fully offline: no Ollama, no Qdrant, no network, no document
parsing, no GPU -- only plain objects and mocks.
"""

from __future__ import annotations

import dataclasses
import inspect
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services import investment_memo as memo_module
from app.services.investment_memo import (
    DO_NOT_PROCEED,
    FURTHER_INVESTIGATION,
    HIGH_RISK,
    STRONG_INTEREST,
    EvidenceItem,
    InvalidMemoInputError,
    InvestmentMemo,
    RedFlag,
    ScoreComponent,
    build_investment_memo,
    recommendation_for_score,
    render_memo_markdown,
)

FROZEN_TIME = datetime(2026, 1, 12, 9, 30, tzinfo=timezone.utc)

FORBIDDEN_METHODS = (
    "parse_document",
    "parse",
    "chunk",
    "embed",
    "embed_text",
    "generate_embeddings",
    "search",
    "query",
    "similarity_search",
    "calculate_score",
    "recalculate",
    "weighted_total",
    "run_llm",
    "generate",
    "complete",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_evidence(
    evidence_id: str = "EV-01",
    claim: str = "ARR grew 212% year over year",
    source_document: str = "helios/pitch_deck.pdf",
    source_location: str = "slide 7",
    confidence: float | None = 0.91,
    excerpt: str | None = "ARR reached $4.2m, up 212% YoY.",
) -> EvidenceItem:
    return EvidenceItem(
        id=evidence_id,
        claim=claim,
        source_document=source_document,
        source_location=source_location,
        confidence=confidence,
        excerpt=excerpt,
    )


def make_red_flag(
    flag_id: str = "RF-01",
    severity: str = "high",
    category: str = "Founder & governance",
    description: str = "Dual-class voting concentrates control with the CEO.",
    evidence_ids: tuple[str, ...] = ("EV-02",),
) -> RedFlag:
    return RedFlag(
        id=flag_id,
        severity=severity,
        category=category,
        description=description,
        evidence_ids=evidence_ids,
    )


def make_component(
    dimension: str = "Team",
    weight: float = 0.2,
    score: float = 90.0,
    rationale: str | None = "Two prior exits; deep domain expertise.",
) -> ScoreComponent:
    return ScoreComponent(
        dimension=dimension, weight=weight, score=score, rationale=rationale
    )


def full_inputs() -> dict[str, object]:
    return {
        "company_name": "Helios Robotics",
        "investment_thesis": (
            "Helios is well placed to consolidate light-industrial "
            "automation with a modular deployment model."
        ),
        "strengths": [
            "Recurring revenue from multi-year service contracts",
            "Proprietary motion-control stack with 89% gross margin",
            "Founding team with two prior successful exits",
        ],
        "risks": [
            "Customer concentration: top three accounts are 58% of revenue",
            "Hardware supply chain exposed to single-source actuators",
            "Regulatory uncertainty in the EU robotics directive",
        ],
        "red_flags": [
            make_red_flag(),
            make_red_flag(
                flag_id="RF-02",
                severity="medium",
                category="Financial reporting",
                description="Two restatements of the 2024 revenue schedule.",
                evidence_ids=(),
            ),
        ],
        "key_questions": [
            "What is net revenue retention across the 2024 cohort?",
            "Which actuator suppliers have qualified second sources?",
            "How defensible is the motion-control stack against incumbents?",
        ],
        "evidence": [
            make_evidence(),
            make_evidence(
                evidence_id="EV-02",
                claim="Top three customers represent 58% of revenue",
                source_document="helios/diligence_data_room.xlsx",
                source_location="sheet Customers, row 14",
                confidence=0.87,
                excerpt=None,
            ),
        ],
        "investment_score": 84.0,
        "score_breakdown": [
            make_component("Team", 0.20, 90.0),
            make_component("Market", 0.25, 82.0, "Large TAM with clear tailwinds."),
            make_component("Product & moat", 0.25, 86.0),
            make_component("Traction", 0.30, 80.0, "Strong growth signals."),
        ],
        "generated_at": FROZEN_TIME,
    }


def make_analysis_mock() -> MagicMock:
    """Stand-in for the existing investor-analysis result object.

    Any forbidden pipeline call raises immediately, so a test fails the
    moment the builder strays outside its orchestration boundary.
    """
    mock = MagicMock(name="InvestorAnalysisResult")
    for method in FORBIDDEN_METHODS:
        getattr(mock, method).side_effect = AssertionError(
            f"builder invoked forbidden pipeline method: {method}"
        )
    mock.company_name = "Helios Robotics"
    mock.investment_thesis = "Thesis supplied by the analysis engine."
    mock.strengths = ["Strong gross margins"]
    mock.risks = ["Customer concentration"]
    mock.key_questions = ["What is the churn rate?"]
    return mock


# ---------------------------------------------------------------------------
# 1-7. Construction and preservation
# ---------------------------------------------------------------------------


def test_complete_memo_builds_with_all_sections() -> None:
    memo = build_investment_memo(**full_inputs())

    assert isinstance(memo, InvestmentMemo)
    assert memo.company_name == "Helios Robotics"
    assert memo.executive_summary
    assert memo.investment_thesis
    assert len(memo.strengths) == 3
    assert len(memo.risks) == 3
    assert len(memo.red_flags) == 2
    assert len(memo.key_questions) == 3
    assert len(memo.evidence) == 2
    assert memo.investment_score == 84.0
    assert len(memo.score_breakdown) == 4
    assert memo.recommendation == STRONG_INTEREST
    assert memo.generated_at == FROZEN_TIME


def test_company_name_preserved() -> None:
    memo = build_investment_memo(
        company_name="Northwind Labs", generated_at=FROZEN_TIME
    )
    assert memo.company_name == "Northwind Labs"


def test_analysis_outputs_preserved() -> None:
    inputs = full_inputs()
    memo = build_investment_memo(**inputs)

    assert memo.investment_thesis == inputs["investment_thesis"]
    assert memo.strengths == tuple(inputs["strengths"])
    assert memo.risks == tuple(inputs["risks"])
    assert memo.key_questions == tuple(inputs["key_questions"])


def test_evidence_preserved_with_provenance_and_order() -> None:
    first = make_evidence()
    second = make_evidence(
        evidence_id="EV-09",
        claim="Pilot programme converted at 40%",
        source_document="helios/crm_export.csv",
        source_location="row 3",
        confidence=0.78,
        excerpt=None,
    )
    memo = build_investment_memo(evidence=[first, second], generated_at=FROZEN_TIME)

    assert memo.evidence == (first, second)
    assert memo.evidence[0].source_document == "helios/pitch_deck.pdf"
    assert memo.evidence[0].source_location == "slide 7"
    assert memo.evidence[0].confidence == 0.91
    assert memo.evidence[0].excerpt == "ARR reached $4.2m, up 212% YoY."


def test_red_flags_preserved() -> None:
    flag = make_red_flag()
    memo = build_investment_memo(red_flags=[flag], generated_at=FROZEN_TIME)

    assert memo.red_flags == (flag,)
    assert memo.red_flags[0].severity == "high"
    assert memo.red_flags[0].evidence_ids == ("EV-02",)


def test_investment_score_passed_through_unchanged() -> None:
    memo = build_investment_memo(investment_score=71.5, generated_at=FROZEN_TIME)
    assert memo.investment_score == 71.5


def test_score_breakdown_preserved() -> None:
    components = [
        make_component("Team", 0.20, 90.0),
        make_component("Market", 0.25, 82.0, None),
    ]
    memo = build_investment_memo(
        investment_score=66.0, score_breakdown=components, generated_at=FROZEN_TIME
    )
    assert memo.score_breakdown == tuple(components)
    assert memo.score_breakdown[1].rationale is None


# ---------------------------------------------------------------------------
# 8-14. Recommendation bands and boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("score", [80.0, 92.5, 100.0])
def test_recommendation_strong_interest_at_or_above_80(score: float) -> None:
    assert recommendation_for_score(score) == STRONG_INTEREST
    memo = build_investment_memo(investment_score=score, generated_at=FROZEN_TIME)
    assert memo.recommendation == STRONG_INTEREST


@pytest.mark.parametrize("score", [60.0, 71.5, 79.9])
def test_recommendation_further_investigation_between_60_and_79(score: float) -> None:
    assert recommendation_for_score(score) == FURTHER_INVESTIGATION
    memo = build_investment_memo(investment_score=score, generated_at=FROZEN_TIME)
    assert memo.recommendation == FURTHER_INVESTIGATION


@pytest.mark.parametrize("score", [40.0, 52.0, 59.9])
def test_recommendation_high_risk_between_40_and_59(score: float) -> None:
    assert recommendation_for_score(score) == HIGH_RISK
    memo = build_investment_memo(investment_score=score, generated_at=FROZEN_TIME)
    assert memo.recommendation == HIGH_RISK


@pytest.mark.parametrize("score", [0.0, 12.0, 39.9])
def test_recommendation_do_not_proceed_below_40(score: float) -> None:
    assert recommendation_for_score(score) == DO_NOT_PROCEED
    memo = build_investment_memo(investment_score=score, generated_at=FROZEN_TIME)
    assert memo.recommendation == DO_NOT_PROCEED


def test_boundary_exactly_80_is_strong_interest() -> None:
    assert recommendation_for_score(80.0) == STRONG_INTEREST
    assert recommendation_for_score(79.999) == FURTHER_INVESTIGATION


def test_boundary_exactly_60_is_further_investigation() -> None:
    assert recommendation_for_score(60.0) == FURTHER_INVESTIGATION
    assert recommendation_for_score(59.999) == HIGH_RISK


def test_boundary_exactly_40_is_high_risk() -> None:
    assert recommendation_for_score(40.0) == HIGH_RISK
    assert recommendation_for_score(39.999) == DO_NOT_PROCEED


# ---------------------------------------------------------------------------
# 15-18. Partial results
# ---------------------------------------------------------------------------


def test_missing_company_name_handled() -> None:
    memo = build_investment_memo(investment_score=62.0, generated_at=FROZEN_TIME)

    assert memo.company_name is None
    assert memo.executive_summary is not None
    assert memo.executive_summary.startswith("The target company")
    markdown = render_memo_markdown(memo)
    assert "## Company" not in markdown
    assert "None" not in markdown


def test_empty_evidence_handled() -> None:
    memo = build_investment_memo(
        evidence=(), investment_score=55.0, generated_at=FROZEN_TIME
    )

    assert memo.evidence == ()
    assert "## Evidence" not in render_memo_markdown(memo)


def test_empty_red_flags_handled() -> None:
    memo = build_investment_memo(
        red_flags=(), investment_score=55.0, generated_at=FROZEN_TIME
    )

    assert memo.red_flags == ()
    assert "## Red Flags" not in render_memo_markdown(memo)


def test_partial_analysis_results_still_produce_valid_memo() -> None:
    score_only = build_investment_memo(investment_score=55.0, generated_at=FROZEN_TIME)
    assert score_only.investment_score == 55.0
    assert score_only.recommendation == HIGH_RISK
    assert score_only.company_name is None
    assert score_only.evidence == ()
    assert "## Key Strengths" not in render_memo_markdown(score_only)

    thesis_only = build_investment_memo(
        investment_thesis="Thesis only.", generated_at=FROZEN_TIME
    )
    assert thesis_only.investment_score is None
    assert thesis_only.recommendation is None
    markdown = render_memo_markdown(thesis_only)
    assert "## Investment Score" not in markdown
    assert "## Recommendation" not in markdown
    assert "## Investment Thesis" in markdown

    flags_only = build_investment_memo(
        red_flags=[make_red_flag()], generated_at=FROZEN_TIME
    )
    assert len(flags_only.red_flags) == 1
    assert flags_only.executive_summary is None

    empty = build_investment_memo(generated_at=FROZEN_TIME)
    assert empty.executive_summary is None
    markdown = render_memo_markdown(empty)
    assert markdown.startswith("# Investment Memo")
    assert "## " not in markdown


# ---------------------------------------------------------------------------
# 19-24. Markdown output
# ---------------------------------------------------------------------------


def test_markdown_includes_populated_sections() -> None:
    markdown = render_memo_markdown(build_investment_memo(**full_inputs()))

    for heading in (
        "# Investment Memo",
        "## Company",
        "## Executive Summary",
        "## Investment Thesis",
        "## Key Strengths",
        "## Risks",
        "## Red Flags",
        "## Key Questions",
        "## Evidence",
        "## Investment Score",
        "## Score Breakdown",
        "## Recommendation",
    ):
        assert heading in markdown
    assert "None" not in markdown


def test_markdown_omits_empty_optional_sections() -> None:
    memo = build_investment_memo(investment_score=84.0, generated_at=FROZEN_TIME)
    markdown = render_memo_markdown(memo)

    for heading in (
        "## Company",
        "## Investment Thesis",
        "## Key Strengths",
        "## Risks",
        "## Red Flags",
        "## Key Questions",
        "## Evidence",
        "## Score Breakdown",
    ):
        assert heading not in markdown
    assert "## Investment Score" in markdown
    assert "## Recommendation" in markdown


def test_markdown_contains_investment_score() -> None:
    markdown = render_memo_markdown(build_investment_memo(**full_inputs()))
    assert "Overall: 84 / 100" in markdown


def test_markdown_contains_recommendation() -> None:
    markdown = render_memo_markdown(build_investment_memo(**full_inputs()))
    assert "**Strong Interest**" in markdown


def test_markdown_preserves_evidence_provenance() -> None:
    markdown = render_memo_markdown(build_investment_memo(**full_inputs()))

    assert "[EV-01]" in markdown
    assert "helios/pitch_deck.pdf" in markdown
    assert "slide 7" in markdown
    assert "(confidence 0.91)" in markdown
    assert '"ARR reached $4.2m, up 212% YoY."' in markdown
    assert "Linked evidence: EV-02" in markdown


def test_markdown_is_deterministic_for_identical_inputs() -> None:
    first = render_memo_markdown(build_investment_memo(**full_inputs()))
    second = render_memo_markdown(build_investment_memo(**full_inputs()))

    assert first == second
    assert hash(first) == hash(second)


def test_naive_generated_at_is_assumed_utc() -> None:
    inputs = full_inputs()
    inputs["generated_at"] = datetime(2026, 1, 12, 9, 30)
    memo = build_investment_memo(**inputs)

    assert memo.generated_at == FROZEN_TIME
    assert render_memo_markdown(memo) == render_memo_markdown(
        build_investment_memo(**full_inputs())
    )


# ---------------------------------------------------------------------------
# 25-28. Orchestration boundary (no scoring, parsing, embeddings, search)
# ---------------------------------------------------------------------------


def test_builder_does_not_recalculate_scores() -> None:
    # Weighted total of these components is 62.6 -- the builder must keep
    # the upstream overall score of 84.0 untouched rather than recompute.
    mismatched = [
        make_component("Team", 0.20, 90.0),
        make_component("Market", 0.25, 55.0),
        make_component("Traction", 0.32, 52.0),
    ]
    component_mock = MagicMock(name="ScoreComponentLike")
    component_mock.dimension = "Moat"
    component_mock.weight = 0.23
    component_mock.score = 71.0
    component_mock.rationale = "Mocked component."
    for method in ("recalculate", "weighted_total", "calculate_score"):
        getattr(component_mock, method).side_effect = AssertionError(
            f"builder invoked forbidden scoring method: {method}"
        )

    memo = build_investment_memo(
        investment_score=84.0,
        score_breakdown=[*mismatched, component_mock],
        generated_at=FROZEN_TIME,
    )

    assert memo.investment_score == 84.0
    assert memo.score_breakdown[-1].dimension == "Moat"
    component_mock.recalculate.assert_not_called()
    component_mock.weighted_total.assert_not_called()
    component_mock.calculate_score.assert_not_called()


def test_scoring_result_object_is_accepted_without_rescoring() -> None:
    scoring_result = SimpleNamespace(
        overall_score=71.5,
        breakdown=[make_component("Team", 0.20, 90.0)],
    )
    memo = build_investment_memo(scoring=scoring_result, generated_at=FROZEN_TIME)

    assert memo.investment_score == 71.5
    assert memo.recommendation == FURTHER_INVESTIGATION
    assert memo.score_breakdown[0].dimension == "Team"

    # Explicit arguments win over the scoring object.
    memo = build_investment_memo(
        scoring=scoring_result, investment_score=88.0, generated_at=FROZEN_TIME
    )
    assert memo.investment_score == 88.0


def test_builder_accepts_existing_analysis_object() -> None:
    analysis = make_analysis_mock()
    memo = build_investment_memo(
        analysis=analysis, investment_score=72.0, generated_at=FROZEN_TIME
    )

    assert memo.company_name == "Helios Robotics"
    assert memo.investment_thesis == "Thesis supplied by the analysis engine."
    assert memo.strengths == ("Strong gross margins",)
    assert memo.risks == ("Customer concentration",)
    assert memo.key_questions == ("What is the churn rate?",)


def test_builder_does_not_parse_documents() -> None:
    analysis = make_analysis_mock()
    build_investment_memo(analysis=analysis, generated_at=FROZEN_TIME)

    analysis.parse_document.assert_not_called()
    analysis.parse.assert_not_called()
    analysis.chunk.assert_not_called()
    assert not any("parse" in name for name, _, _ in analysis.method_calls)


def test_builder_does_not_generate_embeddings() -> None:
    analysis = make_analysis_mock()
    build_investment_memo(analysis=analysis, generated_at=FROZEN_TIME)

    analysis.embed.assert_not_called()
    analysis.embed_text.assert_not_called()
    analysis.generate_embeddings.assert_not_called()
    assert not any("embed" in name for name, _, _ in analysis.method_calls)


def test_builder_does_not_query_vector_store() -> None:
    analysis = make_analysis_mock()
    build_investment_memo(analysis=analysis, generated_at=FROZEN_TIME)

    analysis.search.assert_not_called()
    analysis.query.assert_not_called()
    analysis.similarity_search.assert_not_called()
    assert not any(
        "search" in name or "query" in name for name, _, _ in analysis.method_calls
    )


def test_module_imports_no_pipeline_or_llm_dependencies() -> None:
    source = inspect.getsource(memo_module)
    import_lines = [
        line for line in source.splitlines() if line.startswith(("import ", "from "))
    ]

    assert not any("investment_scoring" in line for line in import_lines)
    assert not any("ollama" in line for line in import_lines)
    assert not any("qdrant" in line.lower() for line in import_lines)
    assert not any("document_pipeline" in line for line in import_lines)
    assert not any("retriev" in line.lower() for line in import_lines)


# ---------------------------------------------------------------------------
# 29. Invalid input handling + misc guarantees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"investment_score": -0.1},
        {"investment_score": 100.1},
        {"investment_score": float("nan")},
        {"investment_score": float("inf")},
        {"investment_score": "high"},
        {"investment_score": True},
        {"company_name": 123},
        {"company_name": "   "},
        {"investment_thesis": 42},
        {"strengths": "not a list"},
        {"strengths": ["fine", 42]},
        {"risks": [7]},
        {"key_questions": [[]]},
        {
            "evidence": [
                {"id": "", "claim": "x", "source_document": "d", "source_location": "l"}
            ]
        },
        {"evidence": [{"id": "EV-1", "claim": "x", "source_document": "d"}]},
        {
            "evidence": [
                {
                    "id": "EV-1",
                    "claim": "x",
                    "source_document": "d",
                    "source_location": "l",
                    "confidence": "high",
                }
            ]
        },
        {
            "red_flags": [
                {
                    "id": "RF-1",
                    "severity": "catastrophic",
                    "category": "c",
                    "description": "d",
                }
            ]
        },
        {"red_flags": [{"id": "RF-1", "severity": "high", "category": "c"}]},
        {"score_breakdown": [{"dimension": "Team", "weight": 1.5, "score": 80}]},
        {"score_breakdown": [{"dimension": "Team", "weight": 0.2, "score": -5}]},
        {"score_breakdown": [{"dimension": "", "weight": 0.2, "score": 80}]},
        {"generated_at": "yesterday"},
    ],
    ids=[
        "score-below-zero",
        "score-above-100",
        "score-nan",
        "score-inf",
        "score-string",
        "score-bool",
        "company-name-int",
        "company-name-blank",
        "thesis-int",
        "strengths-string",
        "strengths-non-str-item",
        "risks-non-str-item",
        "key-questions-nested-list",
        "evidence-empty-id",
        "evidence-missing-location",
        "evidence-bad-confidence",
        "red-flag-bad-severity",
        "red-flag-missing-description",
        "breakdown-weight-too-large",
        "breakdown-negative-score",
        "breakdown-empty-dimension",
        "generated-at-string",
    ],
)
def test_invalid_inputs_rejected(overrides: dict[str, object]) -> None:
    kwargs: dict[str, object] = {"generated_at": FROZEN_TIME}
    kwargs.update(overrides)
    with pytest.raises(InvalidMemoInputError):
        build_investment_memo(**kwargs)


@pytest.mark.parametrize("bad_score", ["abc", None, ["80"], float("nan")])
def test_recommendation_for_score_rejects_invalid_input(bad_score: object) -> None:
    with pytest.raises(InvalidMemoInputError):
        recommendation_for_score(bad_score)


def test_memo_is_immutable() -> None:
    memo = build_investment_memo(**full_inputs())
    with pytest.raises(dataclasses.FrozenInstanceError):
        memo.company_name = "Tampered"  # type: ignore[misc]


def test_invalid_input_error_is_a_value_error() -> None:
    # Matches the project convention of ValueError-based validation errors.
    assert issubclass(InvalidMemoInputError, ValueError)
