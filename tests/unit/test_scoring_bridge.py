"""Unit tests for the canonical -> Task 024 scoring bridge (TASK 028).

Deterministic: uses only the stdlib-only investment_scoring engine and the
bridge. No Ollama, Qdrant, network or filesystem.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.services.investment_scoring import (
    CATEGORY_ORDER,
    RULES,
    score_investment_analysis,
)
from app.services.scoring_bridge import canonical_to_scorer_input


def _first_valid_value(category: str, field: str) -> str:
    """Return the first non-'unknown' allowed enum for a rule field."""
    allowed = [v for v in RULES[category]["fields"][field] if v != "unknown"]
    return allowed[0]


def _stub_result(signals_by_category):
    """Build a minimal canonical-analysis stand-in for the bridge."""
    scoring_signals = {
        category: SimpleNamespace(
            signals=signals, contradictions=tuple(contradictions or ())
        )
        for category, (signals, contradictions) in signals_by_category.items()
    }
    return SimpleNamespace(scoring_signals=scoring_signals)


def _full_valid_signals():
    """Every category, every field, set to a real (non-unknown) enum."""
    out = {}
    for category in CATEGORY_ORDER:
        out[category] = (
            {
                field: _first_valid_value(category, field)
                for field in RULES[category]["fields"]
            },
            [],
        )
    return out


def _overall(result):
    for key in ("overall_score", "score", "overall", "total_score"):
        if key in result:
            return result[key]
    return None


def test_bridge_output_shape_is_accepted_by_validator():
    """The bridge emits the exact shape _validate_analysis requires."""
    result = canonical_to_scorer_input(_stub_result(_full_valid_signals()), "Acme")
    # Should not raise.
    score_investment_analysis(result)
    assert result["company_name"] == "Acme"
    assert set(result["sections"]) == set(CATEGORY_ORDER)
    for category in CATEGORY_ORDER:
        section = result["sections"][category]
        assert set(section["signals"]) == set(RULES[category]["fields"])
        assert isinstance(section["contradictions"], list)


def test_missing_signals_default_to_unknown_not_invented():
    """An analysis with no signals at all yields all-'unknown' (honest)."""
    empty = SimpleNamespace(scoring_signals={})
    result = canonical_to_scorer_input(empty, "Acme")
    for category in CATEGORY_ORDER:
        signals = result["sections"][category]["signals"]
        assert all(value == "unknown" for value in signals.values())


def test_partial_signals_fill_unknown_for_missing_fields():
    """Provided fields pass through; absent fields become 'unknown'."""
    signals_by_category = {
        "team": ({"relevant_founder_experience": "extensive"}, []),
    }
    result = canonical_to_scorer_input(_stub_result(signals_by_category), "Acme")
    team = result["sections"]["team"]["signals"]
    assert team["relevant_founder_experience"] == "extensive"
    # Other team fields defaulted honestly.
    assert team["domain_expertise"] == "unknown"
    # Unmentioned categories fully unknown.
    assert all(v == "unknown" for v in result["sections"]["market"]["signals"].values())


def test_scorer_produces_deterministic_score_for_full_analysis():
    """A complete valid analysis scores, and the score is deterministic."""
    result = canonical_to_scorer_input(_stub_result(_full_valid_signals()), "Acme")
    first = score_investment_analysis(result)
    second = score_investment_analysis(result)
    assert first == second  # deterministic
    overall = _overall(first)
    assert isinstance(overall, (int, float))
    assert 0 <= overall <= 100


def test_insufficient_evidence_yields_honest_none_not_zero():
    """All-unknown signals -> the scorer declines to score (None), never 0."""
    result = canonical_to_scorer_input(
        _stub_result({c: ({}, []) for c in CATEGORY_ORDER}), "Acme"
    )
    scored = score_investment_analysis(result)
    assert _overall(scored) is None  # honest n/a, not a fabricated 0


def test_scorer_never_sees_free_text_scores():
    """The bridge only passes enum signals; no LLM numeric score is involved."""
    result = canonical_to_scorer_input(_stub_result(_full_valid_signals()), "Acme")
    for category in CATEGORY_ORDER:
        for value in result["sections"][category]["signals"].values():
            assert isinstance(value, str)  # enums/unknown only, never numbers
