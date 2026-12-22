"""Normalize LLM output to match the scoring contract enum constraints.

The LLM sometimes outputs values that are semantically similar but don't
exactly match the allowed enum values. This module normalizes those values
to the allowed enum values before validation.
"""

from __future__ import annotations

from typing import Any, Dict

# Mapping of common variations to allowed enum values
# Keys are lowercase variations, values are the allowed enum value
NORMALIZATION_MAP = {
    # scalability: scalable, partial, unclear, unknown
    "scalable": "scalable",
    "highly scalable": "scalable",
    "very scalable": "scalable",
    "highly_scalable": "scalable",
    "supported": "scalable",  # Common LLM variation
    "well_supported": "scalable",
    "well supported": "scalable",
    "partially scalable": "partial",
    "partially_scalable": "partial",
    "partial": "partial",
    "somewhat scalable": "partial",
    "limited scalability": "partial",
    "unclear": "unclear",
    "unclear scalability": "unclear",
    "unknown": "unknown",
    "unknown scalability": "unknown",
    # Add more mappings for other enum fields as needed
    # market_size: large, medium, small, unclear, unknown
    "large": "large",
    "very large": "large",
    "very_large": "large",
    "medium": "medium",
    "moderate": "medium",
    "small": "small",
    "very small": "small",
    "very_small": "small",
    # growth: high, moderate, low, unclear, unknown
    "high": "high",
    "very high": "high",
    "very_high": "high",
    "low": "low",
    "very low": "low",
    "very_low": "low",
    # traction: strong, moderate, weak, unclear, unknown
    "strong": "strong",
    "very strong": "strong",
    "very_strong": "strong",
    "weak": "weak",
    "very weak": "weak",
    "very_weak": "weak",
}


def normalize_value(value: str, field_name: str) -> str:
    """Normalize a value to match the allowed enum value for a field.

    Args:
        value: The value to normalize
        field_name: The field name (for context, not used in current implementation)

    Returns:
        The normalized value
    """
    if not isinstance(value, str):
        return value

    normalized = value.lower().strip()
    return NORMALIZATION_MAP.get(normalized, value)


def normalize_scoring_signals(scoring_signals: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize all values in the scoring_signals section.

    Args:
        scoring_signals: The scoring_signals section from the LLM output

    Returns:
        The normalized scoring_signals section
    """
    if not isinstance(scoring_signals, dict):
        return scoring_signals

    normalized = {}
    for category, signals in scoring_signals.items():
        if isinstance(signals, dict):
            normalized_signals = {}
            for field, value in signals.items():
                if isinstance(value, str):
                    normalized_signals[field] = normalize_value(value, field)
                else:
                    normalized_signals[field] = value
            normalized[category] = normalized_signals
        else:
            normalized[category] = signals

    return normalized


def normalize_llm_output(output: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the entire LLM output to match the scoring contract.

    Args:
        output: The LLM output

    Returns:
        The normalized output
    """
    if not isinstance(output, dict):
        return output

    normalized = output.copy()

    # Normalize scoring_signals if present
    if "scoring_signals" in normalized:
        normalized["scoring_signals"] = normalize_scoring_signals(
            normalized["scoring_signals"]
        )

    return normalized
