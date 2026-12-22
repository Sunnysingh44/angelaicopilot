"""Task 022 - unit tests for the investor analysis prompt and contract.

Pure unit tests: no Ollama, no Qdrant, no external APIs, no real investor
documents. Run with:

    python -m pytest -v tests/unit/rag/test_investor_analysis.py
    PYTHONPATH=. python -m pytest -v
"""

import inspect
import json

import pytest

from app.prompts.prompt_builder import construct_evidence_grounding_prompt
from app.rag import investor_analysis_prompt_builder as prompt_module
from app.rag.evidence import EvidenceItem
from app.rag.investor_analysis_prompt_builder import (
    INVESTOR_ANALYSIS_INSTRUCTIONS,
    INVESTOR_ANALYSIS_SYSTEM_ADDENDUM,
    construct_investor_analysis_prompt,
)
from app.rag.structured_analysis_contract import (
    ANALYSIS_SECTIONS,
    INSUFFICIENT_EVIDENCE,
    AnalysisSection,
    InvalidAnalysisOutputError,
    InvestorAnalysisResult,
    OverallAssessment,
    SourceReference,
    analysis_to_dict,
    parse_investor_analysis,
    validate_investor_analysis,
)

QUESTION = "Is Example Ltd a suitable angel investment at the proposed valuation?"

EVIDENCE = [
    EvidenceItem(
        chunk_text="The company reported £500,000 revenue in FY2025.",
        chunk_id="chunk-0001",
        document_checksum="sum-example-financials",
        filename="Example Ltd Financial Model.xlsx",
        score=0.91,
        metadata={"sheet": "P&L"},
    ),
    EvidenceItem(
        chunk_text="Management forecasts revenue of £1.2m in FY2026.",
        chunk_id="chunk-0002",
        document_checksum="sum-example-financials",
        filename="Example Ltd Financial Model.xlsx",
        score=0.87,
        metadata={"sheet": "Forecasts"},
    ),
]


def _empty_section() -> dict:
    return {"facts": [], "analysis": [], "missing": [], "source_refs": []}


def _valid_payload() -> dict:
    payload = {name: _empty_section() for name in ANALYSIS_SECTIONS}
    payload["financials"] = {
        "facts": ["The company reported £500,000 revenue in FY2025."],
        "analysis": [
            "Inference: the £1.2m FY2026 revenue figure is a management "
            "forecast, not a historical result."
        ],
        "missing": ["No audited accounts were supplied."],
        "source_refs": [
            {
                "document": "Example Ltd Financial Model.xlsx",
                "chunk_id": "chunk-0001",
            },
            {
                "document": "Example Ltd Financial Model.xlsx",
                "chunk_id": "chunk-0002",
            },
        ],
    }
    payload["overall_assessment"] = "mixed"
    return payload


def _combined_prompt() -> str:
    result = construct_investor_analysis_prompt(QUESTION, EVIDENCE)
    return result.system_prompt + "\n" + result.user_prompt


# --- Prompt construction --------------------------------------------------


def test_prompt_can_be_created():
    result = construct_investor_analysis_prompt(QUESTION, EVIDENCE)
    assert result.system_prompt.strip()
    assert result.user_prompt.strip()


def test_user_question_is_preserved():
    result = construct_investor_analysis_prompt(QUESTION, EVIDENCE)
    assert QUESTION in result.user_prompt


def test_evidence_is_included():
    result = construct_investor_analysis_prompt(QUESTION, EVIDENCE)
    for item in EVIDENCE:
        assert item.chunk_text in result.user_prompt


def test_generic_grounding_instructions_remain_present():
    base = construct_evidence_grounding_prompt(QUESTION, EVIDENCE)
    result = construct_investor_analysis_prompt(QUESTION, EVIDENCE)
    assert base.system_prompt.rstrip() in result.system_prompt
    assert base.user_prompt in result.user_prompt


def test_investor_specific_instructions_are_present():
    result = construct_investor_analysis_prompt(QUESTION, EVIDENCE)
    assert INVESTOR_ANALYSIS_SYSTEM_ADDENDUM in result.system_prompt
    assert INVESTOR_ANALYSIS_INSTRUCTIONS in result.user_prompt


def test_prompt_identifies_uk_angel_investor_analysis():
    assert "UK angel investor" in _combined_prompt()


def test_prompt_forbids_inventing_facts():
    assert "Never invent facts" in _combined_prompt()


def test_prompt_requires_identifying_missing_evidence():
    combined = _combined_prompt()
    assert "MISSING INFORMATION" in combined
    assert "due_diligence_gaps" in combined


def test_prompt_distinguishes_facts_from_inference():
    combined = _combined_prompt()
    assert "FACTS:" in combined
    assert "INFERENCE:" in combined
    assert "labelled as inference" in combined


def test_prompt_distinguishes_forecasts_from_history():
    combined = _combined_prompt()
    assert "Treat forecasts" in combined
    assert "historical results" in combined


def test_prompt_requires_identifying_contradictions():
    assert "contradictions" in _combined_prompt()


def test_prompt_handles_seis_eis_cautiously():
    combined = _combined_prompt()
    assert "SEIS/EIS" in combined
    assert "does or does not qualify" in combined


def test_prompt_avoids_definitive_legal_tax_conclusions():
    assert "definitive legal or tax determination" in _combined_prompt()


def test_prompt_does_not_request_investment_recommendation():
    result = construct_investor_analysis_prompt(QUESTION, EVIDENCE)
    assert '"recommendation"' not in result.user_prompt
    assert "investment score" in result.user_prompt.lower()
    assert "BUY / INVEST / DO NOT INVEST" in result.user_prompt


# --- Structured contract ---------------------------------------------------


def test_model_accepts_valid_example():
    result = parse_investor_analysis(json.dumps(_valid_payload()), QUESTION)
    assert isinstance(result, InvestorAnalysisResult)
    assert validate_investor_analysis(result) == []
    assert result.overall_assessment is OverallAssessment.MIXED
    facts = result.section("financials").facts
    assert facts == ["The company reported £500,000 revenue in FY2025."]


def test_model_represents_missing_evidence():
    payload = {name: _empty_section() for name in ANALYSIS_SECTIONS}
    payload["market"]["missing"] = [INSUFFICIENT_EVIDENCE]
    payload["overall_assessment"] = "insufficient_evidence"
    result = parse_investor_analysis(json.dumps(payload), QUESTION)
    assert validate_investor_analysis(result) == []
    assert result.overall_assessment is OverallAssessment.INSUFFICIENT_EVIDENCE
    assert isinstance(result.section("market"), AnalysisSection)
    assert result.section("market").missing == [INSUFFICIENT_EVIDENCE]
    assert result.section("market").is_insufficient


def test_invalid_categorical_values_are_rejected():
    payload = _valid_payload()
    payload["overall_assessment"] = "strong_buy"
    with pytest.raises(InvalidAnalysisOutputError):
        parse_investor_analysis(json.dumps(payload), QUESTION)


def test_invalid_output_is_rejected_not_repaired():
    with pytest.raises(InvalidAnalysisOutputError):
        parse_investor_analysis("this is not JSON", QUESTION)

    payload = _valid_payload()
    payload["market"] = "looks interesting"
    with pytest.raises(InvalidAnalysisOutputError):
        parse_investor_analysis(json.dumps(payload), QUESTION)

    payload = _valid_payload()
    del payload["valuation"]
    with pytest.raises(InvalidAnalysisOutputError):
        parse_investor_analysis(json.dumps(payload), QUESTION)

    payload = _valid_payload()
    payload["gut_feeling"] = "positive"
    with pytest.raises(InvalidAnalysisOutputError):
        parse_investor_analysis(json.dumps(payload), QUESTION)

    payload = _valid_payload()
    payload["team"]["facts"] = [42]
    with pytest.raises(InvalidAnalysisOutputError):
        parse_investor_analysis(json.dumps(payload), QUESTION)


def test_source_references_can_be_represented():
    payload = _valid_payload()
    payload["valuation"]["source_refs"] = [
        {
            "document": "Company Financial Model.xlsx",
            "chunk_id": "chunk-0042",
        }
    ]
    result = parse_investor_analysis(json.dumps(payload), QUESTION)
    assert (
        SourceReference(document="Company Financial Model.xlsx", chunk_id="chunk-0042")
        in result.section("valuation").source_refs
    )
    wire = analysis_to_dict(result)
    assert wire["valuation"]["source_refs"] == [
        {
            "document": "Company Financial Model.xlsx",
            "chunk_id": "chunk-0042",
        }
    ]


def test_prompt_output_is_deterministic():
    first = construct_investor_analysis_prompt(QUESTION, EVIDENCE)
    second = construct_investor_analysis_prompt(QUESTION, EVIDENCE)
    assert first.system_prompt == second.system_prompt
    assert first.user_prompt == second.user_prompt


# --- Layer boundary ---------------------------------------------------------


def test_no_ollama_call_during_unit_testing():
    source = inspect.getsource(prompt_module).lower()
    assert "ollama" not in source
    assert "http" not in source
    assert "requests" not in source


def test_no_rag_retrieval_during_unit_testing():
    source = inspect.getsource(prompt_module).lower()
    assert "retriev" not in source
    assert "vector" not in source
    assert "qdrant" not in source
