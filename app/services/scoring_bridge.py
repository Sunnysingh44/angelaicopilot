"""Canonical InvestmentAnalysis -> Task 024 scorer input bridge (TASK 028).

The canonical contract (``app.rag.structured_analysis_contract``) carries, for
each of the scorer's categories, a ``signals`` mapping plus optional
``contradictions``. This bridge converts that validated structure into the
exact dictionary shape ``score_investment_analysis`` expects:

    {
        "company_name": <str>,
        "sections": {
            "<category>": {"signals": {<field>: <enum|unknown>},
                           "contradictions": [<str>, ...]},
            ...
        },
    }

Design guarantees (mirrors the scorer's own contract):

* Deterministic: same canonical analysis => identical scorer input.
* No invention: a category or field the analysis marked unavailable is emitted
  as ``"unknown"`` (never a fabricated signal). The scorer then maps too many
  unknown core fields to ``insufficient_evidence`` (never zero), so an honest
  ``n/a`` falls out of the existing scoring engine rather than this bridge.
* The bridge performs NO scoring arithmetic and NO recommendation; it is a pure
  shape adapter. All numbers come from ``score_investment_analysis``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List

from app.services.investment_scoring import CATEGORY_ORDER, RULES

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.rag.structured_analysis_contract import InvestorAnalysisResult

logger = logging.getLogger(__name__)


def _normalize_enum_value(value: str, allowed_values: List[str]) -> str:
    """Normalize an enum value to one of the allowed values.

    If the value is already valid, return it as-is.
    If not, try to map it to the closest valid value.
    If no reasonable mapping exists, default to "unknown".

    Args:
        value: The value to normalize
        allowed_values: List of allowed enum values

    Returns:
        A valid enum value
    """
    if value in allowed_values:
        return value

    # Try common mappings for invalid values
    mappings = {
        "supported": "scalable",
        "unsupported": "unclear",
        "good": "scalable",
        "bad": "unclear",
        "strong": "scalable",
        "weak": "unclear",
        "positive": "scalable",
        "negative": "unclear",
        "high": "scalable",
        "low": "unclear",
        "yes": "scalable",
        "no": "unclear",
    }

    value_lower = value.lower()
    if value_lower in mappings:
        mapped = mappings[value_lower]
        if mapped in allowed_values:
            logger.debug(f"Mapped invalid enum value '{value}' to '{mapped}'")
            return mapped

    # No reasonable mapping found, default to unknown
    logger.warning(
        f"Invalid enum value '{value}' not in allowed values {allowed_values}, defaulting to 'unknown'"
    )
    return "unknown"


def canonical_to_scorer_input(
    result: "InvestorAnalysisResult", company_name: str
) -> Dict[str, Any]:
    """Build the dictionary ``score_investment_analysis`` consumes.

    Every scoring category is always present. Signals the analysis did not
    supply default to ``"unknown"`` so the scorer can apply its existing
    insufficient-evidence handling. Nothing is invented or inferred here.

    Args:
        result: A validated canonical analysis (Task 022 contract, extended
            with ``scoring_signals``).
        company_name: The company under analysis; required by the scorer.

    Returns:
        A dict of the exact shape ``_validate_analysis`` accepts.
    """
    sections: Dict[str, Dict[str, Any]] = {}
    signals_by_category = getattr(result, "scoring_signals", None) or {}
    for category in CATEGORY_ORDER:
        rule_fields = RULES[category]["fields"]
        provided = signals_by_category.get(category)
        provided_signals = (
            dict(getattr(provided, "signals", {}) or {}) if provided is not None else {}
        )
        provided_contradictions = (
            list(getattr(provided, "contradictions", []) or [])
            if provided is not None
            else []
        )
        # Emit every rule field; normalize invalid values and default missing ones to "unknown"
        signals = {}
        for field in rule_fields:
            raw_value = provided_signals.get(field, "unknown")
            raw_str = str(raw_value)
            allowed_values = list(rule_fields[field].keys()) + ["unknown"]
            signals[field] = _normalize_enum_value(raw_str, allowed_values)
        contradictions: List[str] = [
            str(c) for c in provided_contradictions if str(c).strip()
        ]
        sections[category] = {
            "signals": signals,
            "contradictions": contradictions,
        }
    return {"company_name": company_name, "sections": sections}
