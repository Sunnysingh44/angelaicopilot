"""Unit tests for the Investment Scoring Engine (TASK 024).

Deterministic fixtures only. No Ollama, no Qdrant, no SQLite, no network,
no real documents. Run with:

    python -m pytest -v tests/unit/test_investment_scoring.py
"""

from __future__ import annotations

import ast
import copy
import inspect

import pytest

from app.services import investment_scoring as engine
from app.services.investment_scoring import (
    CATEGORY_ORDER,
    CATEGORY_WEIGHTS,
    RULES,
    SCORING_VERSION,
    ScoringError,
    score_investment_analysis,
    validate_weights,
)


def _baseline_signals():
    """Fully-evidenced deterministic analysis ('Halyard Marine Systems').

    Hand-computed expectation: overall 80.0 at 100% coverage.
    """
    return {
        "company_name": "Halyard Marine Systems",
        "sector": "Maritime cleantech",
        "stage": "Seed",
        "raise_summary": "Raising 750k GBP for 12%",
        "sections": {
            "team": {
                "signals": {
                    "relevant_founder_experience": "extensive",
                    "domain_expertise": "adjacent",
                    "complementary_skills": "complementary",
                    "execution_capability": "demonstrated",
                    "material_gaps": "minor",
                }
            },
            "market": {
                "signals": {
                    "market_size_evidence": "quantified",
                    "market_growth": "high",
                    "customer_demand_evidence": "demonstrated",
                    "addressable_opportunity": "moderate",
                }
            },
            "product": {
                "signals": {
                    "problem_clarity": "partial",
                    "solution_strength": "adequate",
                    "differentiation": "partial",
                    "product_maturity": "beta",
                    "customer_value_evidence": "indicative",
                }
            },
            "traction": {
                "signals": {
                    "revenue_evidence": "growing",
                    "customer_base": "early",
                    "customer_growth": "moderate",
                    "retention_evidence": "moderate",
                    "other_traction": "none",
                    "revenue_forecasts": "optimistic",
                }
            },
            "business_model": {
                "signals": {
                    "revenue_model_clarity": "partial",
                    "pricing_evidence": "indicative",
                    "margin_evidence": "undisclosed",
                    "scalability": "partial",
                    "repeatability": "partial",
                    "unit_economics": "unproven",
                }
            },
            "financials": {
                "signals": {
                    "actual_revenue_history": "growing",
                    "profitability_path": "heavy_burn",
                    "cash_runway": "adequate",
                    "financial_controls": "basic",
                    "forecast_quality": "optimistic",
                }
            },
            "competitive_position": {
                "signals": {
                    "competitor_mapping": "partial",
                    "differentiation": "clear",
                    "barriers_to_entry": "moderate",
                    "ip_position": "none",
                    "defensibility": "moderate",
                }
            },
            "valuation": {
                "signals": {
                    "terms_stated": "partial",
                    "rationale_provided": "grounded",
                    "valuation_vs_traction": "stretched",
                    "external_comparables_used": "none",
                }
            },
            "risks": {
                "signals": {
                    "commercial_risk": "low",
                    "financial_risk": "moderate",
                    "execution_risk": "moderate",
                    "market_risk": "moderate",
                    "regulatory_risk": "moderate",
                    "concentration_risk": "moderate",
                    "mitigations": "partial",
                }
            },
            "investment_readiness": {
                "signals": {
                    "data_room_completeness": "mostly_complete",
                    "financial_information_available": "yes",
                    "funding_requirement_clear": "partial",
                    "use_of_funds_clear": "clear",
                    "material_dd_gaps": "some",
                    "seis_eis_information": "mentioned",
                }
            },
        },
    }


def _make(unknown_core=None, risks=None, remove_section=None, bad_signal=None):
    analysis = _baseline_signals()
    for category_field in unknown_core or []:
        category, field = category_field
        analysis["sections"][category]["signals"][field] = "unknown"
    if risks is not None:
        analysis["sections"]["risks"]["signals"] = risks
    if remove_section:
        del analysis["sections"][remove_section]
    if bad_signal:
        category, field, value = bad_signal
        analysis["sections"][category]["signals"][field] = value
    return analysis


def _category(result, name):
    return next(c for c in result["categories"] if c["category"] == name)


# --- 1. engine initialises ---------------------------------------------------
def test_engine_initialises():
    result = score_investment_analysis(_baseline_signals())
    for key in (
        "overall_score",
        "coverage_percentage",
        "categories",
        "strengths",
        "weaknesses",
        "insufficient_evidence",
        "scoring_version",
    ):
        assert key in result


# --- 2. all ten categories ---------------------------------------------------
def test_all_ten_categories_present():
    result = score_investment_analysis(_baseline_signals())
    assert [c["category"] for c in result["categories"]] == list(CATEGORY_ORDER)


# --- 3. weights total 100 ----------------------------------------------------
def test_weights_total_exactly_100():
    assert sum(CATEGORY_WEIGHTS.values()) == 100


# --- 4. category scores within 0-10 ------------------------------------------
def test_category_scores_within_range():
    result = score_investment_analysis(_baseline_signals())
    for c in result["categories"]:
        if c["score"] is not None:
            assert isinstance(c["score"], int) and 0 <= c["score"] <= 10


# --- 5. overall normalised 0-100 ----------------------------------------------
def test_overall_normalised():
    result = score_investment_analysis(_baseline_signals())
    assert result["overall_score"] is None or 0 <= result["overall_score"] <= 100


# --- 6. deterministic overall for fully scored analysis ------------------------
def test_fully_scored_deterministic_overall():
    result = score_investment_analysis(_baseline_signals())
    assert result["overall_score"] == 80.0
    assert result["coverage_percentage"] == 100


# --- 7. repeated input -> identical output -------------------------------------
def test_repeat_input_identical_output():
    a = score_investment_analysis(_baseline_signals())
    b = score_investment_analysis(_baseline_signals())
    assert a == b


# --- 8. weighted contributions --------------------------------------------------
def test_weighted_contributions():
    result = score_investment_analysis(_baseline_signals())
    for c in result["categories"]:
        if c["status"] == "scored":
            assert c["weighted_contribution"] == round(
                c["score"] * c["weight_percent"] / 10, 2
            )
        else:
            assert c["weighted_contribution"] is None


# --- 9. overall calculation -------------------------------------------------------
def test_overall_calculation():
    analysis = _make(
        unknown_core=[
            ("valuation", "terms_stated"),
            ("valuation", "rationale_provided"),
        ]
    )
    result = score_investment_analysis(analysis)
    scored = [c for c in result["categories"] if c["status"] == "scored"]
    points = sum(c["weighted_contribution"] for c in scored)
    weight = sum(c["weight_percent"] for c in scored)
    assert result["overall_score"] == round(points / weight * 100, 1)


# --- 10/11. missing evidence is not zero -------------------------------------------
def test_missing_evidence_is_not_zero():
    analysis = _make(
        unknown_core=[
            ("valuation", "terms_stated"),
            ("valuation", "rationale_provided"),
        ]
    )
    valuation = _category(score_investment_analysis(analysis), "valuation")
    assert valuation["score"] is None
    assert valuation["status"] == "insufficient_evidence"
    assert valuation["score"] != 0


def test_insufficient_representation():
    analysis = _make(
        unknown_core=[
            ("valuation", "terms_stated"),
            ("valuation", "rationale_provided"),
        ]
    )
    result = score_investment_analysis(analysis)
    assert result["insufficient_evidence"] == ["valuation"]
    valuation = _category(result, "valuation")
    assert valuation["weighted_contribution"] is None
    assert valuation["missing_fields"]


# --- 12/13/14. coverage ------------------------------------------------------------
def test_coverage_percentage():
    analysis = _make(
        unknown_core=[
            ("valuation", "terms_stated"),
            ("valuation", "rationale_provided"),
        ]
    )
    result = score_investment_analysis(analysis)
    assert result["coverage_percentage"] == 95  # 100% - valuation 5%


def test_normalised_when_missing():
    analysis = _make(
        unknown_core=[
            ("valuation", "terms_stated"),
            ("valuation", "rationale_provided"),
        ]
    )
    result = score_investment_analysis(analysis)
    # baseline points 80.0 minus valuation contribution 3.5 = 76.5 over 95%
    assert result["weighted_points"] == 76.5
    assert result["overall_score"] == 80.5  # (76.5 / 95) x 100, 1 d.p.


def test_coverage_reflects_available_weight():
    analysis = _make(
        unknown_core=[
            ("traction", "revenue_evidence"),
            ("traction", "customer_growth"),
            ("financials", "actual_revenue_history"),
            ("financials", "cash_runway"),
            ("competitive_position", "differentiation"),
            ("competitive_position", "barriers_to_entry"),
            ("valuation", "terms_stated"),
            ("valuation", "rationale_provided"),
        ]
    )
    result = score_investment_analysis(analysis)
    missing = sum(CATEGORY_WEIGHTS[c] for c in result["insufficient_evidence"])
    assert result["coverage_percentage"] == 60
    assert missing == 40
    assert result["coverage_percentage"] + missing == 100


# --- 15/16. rationales ----------------------------------------------------------------
def test_rationales_present_for_scored():
    result = score_investment_analysis(_baseline_signals())
    for c in result["categories"]:
        if c["status"] == "scored":
            assert c["rationale"].startswith("base 5")


def test_missing_evidence_rationale():
    analysis = _make(
        unknown_core=[
            ("valuation", "terms_stated"),
            ("valuation", "rationale_provided"),
        ]
    )
    valuation = _category(score_investment_analysis(analysis), "valuation")
    assert valuation["rationale"].startswith("Insufficient evidence:")
    assert "NOT scored zero" in valuation["rationale"]


# --- 17. risk direction ------------------------------------------------------------------
def test_risk_direction():
    low = _make(
        risks={
            "commercial_risk": "low",
            "financial_risk": "low",
            "execution_risk": "low",
            "market_risk": "low",
            "regulatory_risk": "low",
            "concentration_risk": "low",
            "mitigations": "strong",
        }
    )
    high = _make(
        risks={
            "commercial_risk": "high",
            "financial_risk": "high",
            "execution_risk": "high",
            "market_risk": "high",
            "regulatory_risk": "high",
            "concentration_risk": "high",
            "mitigations": "absent",
        }
    )
    assert _category(score_investment_analysis(low), "risks")["score"] == 10
    assert _category(score_investment_analysis(high), "risks")["score"] == 0


# --- 18. forecasts are not traction ---------------------------------------------------------
def test_forecasts_are_not_traction():
    a = _baseline_signals()
    b = copy.deepcopy(a)
    a["sections"]["traction"]["signals"]["revenue_forecasts"] = "optimistic"
    b["sections"]["traction"]["signals"]["revenue_forecasts"] = "none"
    ra = _category(score_investment_analysis(a), "traction")
    rb = _category(score_investment_analysis(b), "traction")
    assert ra["score"] == rb["score"]  # forecasts carry zero weight
    forecast_only = _make(
        unknown_core=[
            ("traction", "revenue_evidence"),
            ("traction", "customer_growth"),
            ("traction", "retention_evidence"),
        ]
    )
    traction = _category(score_investment_analysis(forecast_only), "traction")
    assert traction["status"] == "insufficient_evidence"


# --- 19. valuation uses no external data -----------------------------------------------------
def test_valuation_no_external_data():
    result = score_investment_analysis(_baseline_signals())
    valuation = _category(result, "valuation")
    assert "no external market data used" in valuation["rationale"]
    # only stated terms drive the score: no multiples, no comparables in the rules
    assert "external_comparables_used" in RULES["valuation"]["fields"]
    assert list(RULES["valuation"]["fields"]["external_comparables_used"]) == ["none"]


# --- 20. no SEIS/EIS eligibility ---------------------------------------------------------------
def test_no_seis_eis_eligibility():
    result = score_investment_analysis(_baseline_signals())
    text = str(result).lower()
    for claim in (
        "is eligible",
        "eligible for",
        "eligibility confirmed",
        "qualifies for",
        "tax relief",
    ):
        assert claim not in text
    readiness = _category(result, "investment_readiness")
    assert "no eligibility determination made" in readiness["rationale"]


# --- 21. no recommendation -----------------------------------------------------------------------
def test_no_recommendation():
    result = score_investment_analysis(_baseline_signals())
    assert result["recommendation"] is None
    assert result["is_recommendation"] is False
    text = str(result).lower()
    for verdict in ("do not invest", "invest now", "reject", "strong buy", "pass on"):
        assert verdict not in text


# --- 22. version -------------------------------------------------------------------------------------
def test_scoring_version_present():
    result = score_investment_analysis(_baseline_signals())
    assert result["scoring_version"] == SCORING_VERSION == "1.0"


# --- 23-26. validation --------------------------------------------------------------------------------
def test_invalid_signal_rejected():
    with pytest.raises(ScoringError):
        score_investment_analysis(
            _make(bad_signal=("team", "relevant_founder_experience", "kinda-strong"))
        )


def test_invalid_weights_rejected():
    with pytest.raises(ScoringError):
        validate_weights({"team": 50, "market": 49})


def test_weights_cannot_exceed_100():
    with pytest.raises(ScoringError):
        validate_weights({"team": 55, "market": 50})


def test_invalid_analysis_rejected():
    with pytest.raises(ScoringError):
        score_investment_analysis(_make(remove_section="valuation"))
    with pytest.raises(ScoringError):
        score_investment_analysis("not an analysis")


# --- 27-32. purity: no LLM / RAG / Qdrant / SQLite / filesystem / network -----------------------------
ALLOWED_IMPORTS = {"__future__", "annotations", "math"}


def _engine_identifiers():
    """Every identifier the engine actually references (imports, names, attrs).

    Docstrings and comments are ignored on purpose: they may *state* the
    guarantee ("no Ollama in the scoring path") without *using* any of it.
    """
    tree = ast.parse(inspect.getsource(engine))
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            ids.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            ids.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Name):
            ids.add(node.id)
        elif isinstance(node, ast.Attribute):
            ids.add(node.attr)
    return ids


def test_no_llm_calls():
    assert not (
        _engine_identifiers() & {"ollama", "qwen", "openai", "llama", "transformers"}
    )
    result = score_investment_analysis(_baseline_signals())
    assert isinstance(result, dict)  # synchronous plain data, not a future/promise


def test_no_rag():
    assert not (
        _engine_identifiers()
        & {"retriever", "retrieve", "retrieval", "embedding", "embeddings"}
    )


def test_no_qdrant():
    assert not (
        _engine_identifiers() & {"qdrant", "qdrant_client", "vector_store", "vectors"}
    )


def test_no_sqlite():
    assert not (_engine_identifiers() & {"sqlite", "sqlite3", "sqlalchemy", "cursor"})


def test_no_filesystem_documents():
    assert not (
        _engine_identifiers() & {"open", "Path", "pathlib", "os", "shutil", "glob"}
    )


def test_no_network_and_only_stdlib_imports():
    tree = ast.parse(inspect.getsource(engine))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add((node.module or "").split(".")[0])
    assert imports <= ALLOWED_IMPORTS
    assert not (
        _engine_identifiers()
        & {"requests", "httpx", "urllib", "aiohttp", "socket", "ftplib"}
    )
    a = score_investment_analysis(_baseline_signals())
    b = score_investment_analysis(_baseline_signals())
    assert a == b  # offline determinism
