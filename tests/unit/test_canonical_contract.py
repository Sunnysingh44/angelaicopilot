"""Unit tests for the canonical analysis contract's scoring_signals (TASK 028).

Deterministic. Exercises parse_investor_analysis / analysis_to_dict from
app.rag.structured_analysis_contract after the TASK 028 extension. No Ollama,
Qdrant, network or filesystem.
"""

from __future__ import annotations

import json

import pytest

from app.rag.structured_analysis_contract import (
    ANALYSIS_SECTIONS,
    InvalidAnalysisOutputError,
    analysis_to_dict,
    parse_investor_analysis,
)
from app.services.investment_scoring import CATEGORY_ORDER, RULES

QUESTION = "Should I invest in this company?"


def _first_valid(category: str, field: str) -> str:
    return next(v for v in RULES[category]["fields"][field] if v != "unknown")


def _valid_payload(**extra_top_level) -> dict:
    """A minimal contract-valid payload (16 sections + overall_assessment)."""
    payload = {
        name: {"facts": [], "analysis": [], "missing": [], "source_refs": []}
        for name in ANALYSIS_SECTIONS
    }
    payload["overall_assessment"] = "mixed"
    payload.update(extra_top_level)
    return payload


def _parse(payload: dict):
    return parse_investor_analysis(json.dumps(payload), QUESTION)


def test_valid_analysis_without_signals_yields_all_unknown():
    """Absent scoring_signals -> every category/field honestly 'unknown'."""
    result = _parse(_valid_payload())
    assert set(result.scoring_signals) == set(CATEGORY_ORDER)
    for category in CATEGORY_ORDER:
        signals = result.scoring_signals[category].signals
        assert set(signals) == set(RULES[category]["fields"])
        assert all(v == "unknown" for v in signals.values())


def test_valid_scoring_signals_are_parsed():
    """Provided valid signals are carried through unchanged."""
    value = _first_valid("team", "relevant_founder_experience")
    payload = _valid_payload(
        scoring_signals={
            "team": {
                "signals": {"relevant_founder_experience": value},
                "contradictions": [],
            }
        }
    )
    result = _parse(payload)
    team = result.scoring_signals["team"]
    assert team.signals["relevant_founder_experience"] == value
    # Unprovided team fields default to unknown.
    assert team.signals["domain_expertise"] == "unknown"


def test_unknown_is_an_allowed_explicit_value():
    payload = _valid_payload(
        scoring_signals={
            "market": {
                "signals": {"market_size_evidence": "unknown"},
                "contradictions": [],
            }
        }
    )
    result = _parse(payload)
    assert result.scoring_signals["market"].signals["market_size_evidence"] == "unknown"


def test_extra_signal_fields_are_ignored_not_fatal():
    """A signal key that is not part of the rule pack is ignored (harmless)."""
    payload = _valid_payload(
        scoring_signals={
            "team": {
                "signals": {
                    "relevant_founder_experience": _first_valid(
                        "team", "relevant_founder_experience"
                    ),
                    "some_future_field": "anything",
                },
                "contradictions": [],
            }
        }
    )
    result = _parse(payload)  # must not raise
    assert "some_future_field" not in result.scoring_signals["team"].signals


def test_invalid_signal_value_triggers_contract_rejection():
    """An out-of-vocabulary value is rejected (engine will retry, then fail)."""
    payload = _valid_payload(
        scoring_signals={
            "team": {
                "signals": {"relevant_founder_experience": "bogus"},
                "contradictions": [],
            }
        }
    )
    with pytest.raises(InvalidAnalysisOutputError):
        _parse(payload)


def test_non_string_signal_value_is_rejected():
    payload = _valid_payload(
        scoring_signals={
            "team": {"signals": {"domain_expertise": 5}, "contradictions": []}
        }
    )
    with pytest.raises(InvalidAnalysisOutputError):
        _parse(payload)


def test_missing_category_defaults_fully_unknown():
    """Only some categories provided -> the rest are all-unknown, not dropped."""
    payload = _valid_payload(
        scoring_signals={
            "team": {"signals": {}, "contradictions": []},
        }
    )
    result = _parse(payload)
    assert set(result.scoring_signals) == set(CATEGORY_ORDER)
    assert all(
        v == "unknown" for v in result.scoring_signals["valuation"].signals.values()
    )


def test_analysis_to_dict_round_trips_signals():
    """Serialisation preserves the scoring_signals block losslessly."""
    value = _first_valid("traction", "revenue_evidence")
    payload = _valid_payload(
        scoring_signals={
            "traction": {
                "signals": {"revenue_evidence": value},
                "contradictions": ["x vs y"],
            }
        }
    )
    result = _parse(payload)
    serialised = analysis_to_dict(result)
    assert (
        serialised["scoring_signals"]["traction"]["signals"]["revenue_evidence"]
        == value
    )
    assert serialised["scoring_signals"]["traction"]["contradictions"] == ["x vs y"]


def test_contract_never_fabricates_missing_sections():
    """A parse with no signals never invents a scored/positive signal."""
    result = _parse(_valid_payload())
    for category in CATEGORY_ORDER:
        assert set(result.scoring_signals[category].signals.values()) == {"unknown"}
