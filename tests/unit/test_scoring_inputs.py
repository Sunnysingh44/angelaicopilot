"""TASK 027.1 — scoring-input diagnosis regressions (deterministic, no LLM)."""

from __future__ import annotations

from types import SimpleNamespace

from app.services.investment_scoring import (
    CATEGORY_ORDER,
    RULES,
    score_investment_analysis,
)
from app.services.scoring_bridge import canonical_to_scorer_input


def _valid(category: str, field: str) -> str:
    return next(v for v in RULES[category]["fields"][field] if v != "unknown")


def _result(signals_by_category: dict) -> SimpleNamespace:
    scoring_signals = {
        category: SimpleNamespace(signals=signals, contradictions=())
        for category, signals in signals_by_category.items()
    }
    return SimpleNamespace(scoring_signals=scoring_signals)


def _overall(scored: dict):
    for key in ("overall_score", "score", "overall", "total_score"):
        if scored.get(key) is not None:
            return scored[key]
    return None


def test_valid_scoring_inputs_produce_a_real_score():
    full = {
        category: {
            field: _valid(category, field) for field in RULES[category]["fields"]
        }
        for category in CATEGORY_ORDER
    }
    scored = score_investment_analysis(canonical_to_scorer_input(_result(full), "Acme"))
    overall = _overall(scored)
    assert overall is not None
    assert 0 <= float(overall) <= 100


def test_missing_scoring_inputs_produce_controlled_insufficient_result():
    scored = score_investment_analysis(canonical_to_scorer_input(_result({}), "Acme"))
    assert _overall(scored) is None  # honest n/a, never zero or fabricated


def test_adapter_does_not_silently_discard_provided_signals():
    provided = {"team": {"relevant_founder_experience": "extensive"}}
    out = canonical_to_scorer_input(_result(provided), "Acme")
    assert (
        out["sections"]["team"]["signals"]["relevant_founder_experience"] == "extensive"
    )
    # Every category still present for the validator.
    assert set(out["sections"]) == set(CATEGORY_ORDER)


def test_scorer_remains_deterministic():
    full = {
        category: {
            field: _valid(category, field) for field in RULES[category]["fields"]
        }
        for category in CATEGORY_ORDER
    }
    scorer_input = canonical_to_scorer_input(_result(full), "Acme")
    assert score_investment_analysis(scorer_input) == score_investment_analysis(
        scorer_input
    )
