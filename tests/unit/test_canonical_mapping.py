"""Canonical mapping -> Task 024 scorer integration tests (TASK 028.1).

Deterministic. Uses only the stdlib-only scoring engine, the scoring bridge
and the analysis contract. No Ollama, Qdrant, network or filesystem.

These tests pin the exact path:
    canonical InvestmentAnalysis -> canonical_to_scorer_input -> score_investment_analysis
and assert that supported evidence yields a score while genuinely missing
evidence yields the scorer's legitimate insufficient-evidence result.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from app.rag.structured_analysis_contract import (
    ANALYSIS_SECTIONS,
    parse_investor_analysis,
)
from app.services.investment_scoring import (
    CATEGORY_ORDER,
    RULES,
    score_investment_analysis,
)
from app.services.scoring_bridge import canonical_to_scorer_input

QUESTION = "Should I invest in this company?"


def _valid_value(category: str, field: str) -> str:
    return next(v for v in RULES[category]["fields"][field] if v != "unknown")


def _full_signals() -> dict:
    return {
        category: {
            field: _valid_value(category, field) for field in RULES[category]["fields"]
        }
        for category in CATEGORY_ORDER
    }


def _stub_result(signals_by_category: dict) -> SimpleNamespace:
    scoring_signals = {
        category: SimpleNamespace(signals=signals, contradictions=())
        for category, signals in signals_by_category.items()
    }
    return SimpleNamespace(scoring_signals=scoring_signals)


def _overall(result: dict):
    for key in ("overall_score", "score", "overall", "total_score"):
        if result.get(key) is not None:
            return result[key]
    return None


# --- supported evidence populates scoring inputs ---------------------------


def test_supported_evidence_yields_a_real_score():
    scorer_input = canonical_to_scorer_input(_stub_result(_full_signals()), "Acme")
    scored = score_investment_analysis(scorer_input)
    overall = _overall(scored)
    assert overall is not None
    assert 0 <= float(overall) <= 100


def test_scorer_input_exposes_every_category_and_field():
    scorer_input = canonical_to_scorer_input(_stub_result(_full_signals()), "Acme")
    assert set(scorer_input["sections"]) == set(CATEGORY_ORDER)
    for category in CATEGORY_ORDER:
        assert set(scorer_input["sections"][category]["signals"]) == set(
            RULES[category]["fields"]
        )


# --- missing evidence stays unknown -> legitimate insufficient ------------


def test_missing_evidence_yields_legitimate_insufficient_result():
    scorer_input = canonical_to_scorer_input(_stub_result({}), "Acme")
    scored = score_investment_analysis(scorer_input)
    assert _overall(scored) is None  # honest n/a, never a fabricated number


def test_absent_fields_become_unknown_not_invented():
    partial = {"team": {"relevant_founder_experience": "extensive"}}
    scorer_input = canonical_to_scorer_input(_stub_result(partial), "Acme")
    team = scorer_input["sections"]["team"]["signals"]
    assert team["relevant_founder_experience"] == "extensive"
    assert team["domain_expertise"] == "unknown"  # not invented


# --- canonical contract carries signals + provenance -----------------------


def _payload(**extra) -> dict:
    payload = {
        name: {"facts": [], "analysis": [], "missing": [], "source_refs": []}
        for name in ANALYSIS_SECTIONS
    }
    payload["overall_assessment"] = "mixed"
    payload.update(extra)
    return payload


def test_contract_accepts_scoring_signals():
    payload = _payload(scoring_signals={"team": {"signals": _full_signals()["team"]}})
    result = parse_investor_analysis(json.dumps(payload), QUESTION)
    team = result.scoring_signals["team"].signals
    assert team["relevant_founder_experience"] == _valid_value(
        "team", "relevant_founder_experience"
    )


def test_contract_defaults_absent_signals_to_unknown():
    result = parse_investor_analysis(json.dumps(_payload()), QUESTION)
    for category in CATEGORY_ORDER:
        assert set(result.scoring_signals[category].signals.values()) == {"unknown"}


def test_provenance_source_refs_are_preserved():
    payload = _payload()
    payload["financials"]["source_refs"] = [
        {"document": "Financial_Model.xlsx", "chunk_id": "abc123"}
    ]
    result = parse_investor_analysis(json.dumps(payload), QUESTION)
    refs = result.sections["financials"].source_refs
    assert len(refs) == 1
    assert refs[0].document == "Financial_Model.xlsx"
    assert refs[0].chunk_id == "abc123"


def test_scorer_is_deterministic_for_identical_input():
    scorer_input = canonical_to_scorer_input(_stub_result(_full_signals()), "Acme")
    assert score_investment_analysis(scorer_input) == score_investment_analysis(
        scorer_input
    )
