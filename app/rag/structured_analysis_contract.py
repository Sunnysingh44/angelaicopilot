"""Structured analysis contract for UK angel-investor analysis.

This module defines the data contract for investment analysis results,
including the validation and parsing of structured investor analysis outputs.
"""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)


class InvestmentRecommendation(str, Enum):
    """Enum for investment recommendations."""

    STRONG_BUY = "strong_buy"
    BUY = "buy"
    HOLD = "hold"
    SELL = "sell"
    STRONG_SELL = "strong_sell"


class OverallAssessment(str, Enum):
    """Enum for overall assessment of investment opportunity."""

    COMPELLING = "compelling"
    PROMISING = "promising"
    MIXED = "mixed"
    CONCERNING = "concerning"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class SourceReference(BaseModel):
    """Reference to a source document and chunk."""

    document: str = Field(..., description="Name of the document")
    chunk_id: str = Field(..., description="ID of the chunk")


class AnalysisSection(BaseModel):
    """A section of the investor analysis."""

    facts: List[str] = Field(default_factory=list, description="List of facts")
    analysis: List[str] = Field(default_factory=list, description="List of analysis")
    missing: List[str] = Field(
        default_factory=list, description="List of missing information"
    )
    source_refs: List[SourceReference] = Field(
        default_factory=list, description="List of source references"
    )

    @field_validator("facts", "analysis", "missing", mode="before")
    @classmethod
    def ensure_list(cls, v):
        """Convert string to single-item list if needed."""
        if isinstance(v, str):
            return [v]
        return v

    @property
    def is_insufficient(self) -> bool:
        """Check if this section has insufficient evidence."""
        return INSUFFICIENT_EVIDENCE in self.missing


# The 16 analysis sections — must match the prompt builder's JSON shape.
ANALYSIS_SECTIONS = [
    "company_overview",
    "investment_thesis",
    "key_strengths",
    "key_concerns",
    "market",
    "business_model",
    "traction",
    "financials",
    "valuation",
    "team",
    "competition",
    "risks",
    "opportunities",
    "due_diligence_gaps",
    "seis_eis",
    "evidence_quality",
]


# All known top-level field names on InvestorAnalysisResult.
# Used by the before-validator to strip unknown keys the LLM may emit.
_KNOWN_TOP_LEVEL_FIELDS = {
    "question",
    *ANALYSIS_SECTIONS,
    "overall_assessment",
    "investment_recommendation",
    "confidence_score",
    "scoring_signals",
}


class ScoringSignalCategory(BaseModel):
    """Qualitative signals for one scoring category."""

    signals: Dict[str, str] = Field(default_factory=dict)
    contradictions: List[str] = Field(default_factory=list)


def _coerce_overall_assessment(value: Any) -> str:
    """Coerce an LLM-supplied overall_assessment into a valid enum string.

    The LLM sometimes returns a dict (e.g. ``{"strengths": [...], "risks": [...]}``)
    instead of the required enum string. This function extracts a reasonable
    default from the dict's keys, or falls back to "mixed".
    """
    if isinstance(value, OverallAssessment):
        return value.value
    if isinstance(value, str):
        # Accept any valid enum value (case-insensitive)
        lower = value.strip().lower()
        valid_values = {e.value for e in OverallAssessment}
        if lower in valid_values:
            return lower
        # Try to map common synonyms
        synonyms = {
            "positive": "promising",
            "negative": "concerning",
            "neutral": "mixed",
            "good": "promising",
            "bad": "concerning",
            "strong": "compelling",
            "weak": "concerning",
        }
        return synonyms.get(lower, "mixed")
    if isinstance(value, dict):
        keys_lower = {k.lower() for k in value.keys()}
        has_strengths = bool(keys_lower & {"strengths", "key_strengths", "pros"})
        has_risks = bool(keys_lower & {"risks", "concerns", "key_concerns", "cons"})
        if has_strengths and not has_risks:
            return "promising"
        if has_risks and not has_strengths:
            return "concerning"
        if has_strengths and has_risks:
            return "mixed"
        return "mixed"
    # Anything else — fall back to the default
    return "mixed"


class InvestorAnalysisResult(BaseModel):
    """Data model for structured investor analysis results."""

    question: Optional[str] = Field(None, description="The original question")

    # 16 analysis sections (required)
    company_overview: AnalysisSection = Field(...)
    investment_thesis: AnalysisSection = Field(...)
    key_strengths: AnalysisSection = Field(...)
    key_concerns: AnalysisSection = Field(...)
    market: AnalysisSection = Field(...)
    business_model: AnalysisSection = Field(...)
    traction: AnalysisSection = Field(...)
    financials: AnalysisSection = Field(...)
    valuation: AnalysisSection = Field(...)
    team: AnalysisSection = Field(...)
    competition: AnalysisSection = Field(...)
    risks: AnalysisSection = Field(...)
    opportunities: AnalysisSection = Field(...)
    due_diligence_gaps: AnalysisSection = Field(default_factory=AnalysisSection)
    seis_eis: AnalysisSection = Field(default_factory=AnalysisSection)
    evidence_quality: AnalysisSection = Field(default_factory=AnalysisSection)
    overall_assessment: OverallAssessment = Field(
        default=OverallAssessment.MIXED, description="Overall assessment"
    )
    investment_recommendation: Optional[InvestmentRecommendation] = Field(
        None, description="Investment recommendation"
    )
    confidence_score: Optional[float] = Field(
        None, description="Confidence score (0.0-1.0)"
    )
    scoring_signals: Dict[str, ScoringSignalCategory] = Field(
        default_factory=dict,
        description="Qualitative scoring signals per category",
    )

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    @model_validator(mode="before")
    @classmethod
    def strip_unknown_top_level_keys(cls, data: Any) -> Any:
        """Remove top-level keys the LLM added that are not part of the contract.

        LLMs sometimes emit extra fields (e.g. ``scoring``, ``summary``,
        ``recommendation``) that are not defined in the schema. Rather than
        rejecting the entire output, we strip them before validation.
        """
        if not isinstance(data, dict):
            return data
        return {k: v for k, v in data.items() if k in _KNOWN_TOP_LEVEL_FIELDS}

    @field_validator("overall_assessment", mode="before")
    @classmethod
    def coerce_overall_assessment(cls, v: Any) -> Any:
        """Coerce a dict into a valid OverallAssessment value.

        The LLM sometimes returns a dict (e.g. ``{"strengths": [...], "risks": [...]}``)
        instead of the required enum string. We coerce dicts to a reasonable default.
        Invalid strings are passed through so Pydantic rejects them (preserving
        the contract's strictness for non-dict values).
        """
        if isinstance(v, dict):
            return _coerce_overall_assessment(v)
        # For strings and other types, pass through unchanged.
        # Pydantic will reject invalid enum values with a clear error.
        return v

    def model_post_init(self, __context: Any) -> None:
        """Default missing scoring-signal categories to all-unknown."""
        from app.services.investment_scoring import CATEGORY_ORDER, RULES

        for category in CATEGORY_ORDER:
            if category not in self.scoring_signals:
                self.scoring_signals[category] = ScoringSignalCategory(
                    signals={field: "unknown" for field in RULES[category]["fields"]},
                    contradictions=[],
                )
            else:
                cat = self.scoring_signals[category]
                # Fill missing fields with "unknown"
                for field_name in RULES[category]["fields"]:
                    if field_name not in cat.signals:
                        cat.signals[field_name] = "unknown"
                # Strip unknown extra keys
                known = set(RULES[category]["fields"])
                cat.signals = {k: v for k, v in cat.signals.items() if k in known}

    @property
    def sections(self) -> Dict[str, AnalysisSection]:
        """Return a dict of section_name -> AnalysisSection."""
        return {name: getattr(self, name) for name in ANALYSIS_SECTIONS}

    def section(self, name: str) -> AnalysisSection:
        """Get a section by name."""
        if name not in ANALYSIS_SECTIONS:
            raise ValueError(f"Invalid section name: {name}")
        return getattr(self, name)


class InvalidAnalysisOutputError(Exception):
    """Custom exception for invalid analysis output."""

    pass


def validate_investor_analysis(data: InvestorAnalysisResult) -> List[str]:
    """Validate an investor analysis result.

    Args:
         InvestorAnalysisResult to validate

    Returns:
        List of validation errors
    """
    errors = []
    try:
        data.model_validate(data)
    except ValidationError as e:
        for error in e.errors():
            errors.append(f"{error['loc']}: {error['msg']}")

    return errors


def analysis_to_dict(analysis: InvestorAnalysisResult) -> Dict[str, Any]:
    """Convert an InvestorAnalysisResult back to a dictionary.

    Args:
        analysis: InvestorAnalysisResult instance

    Returns:
        Dictionary representation of the analysis
    """
    return analysis.model_dump()


def parse_investor_analysis(text: str, question: str) -> InvestorAnalysisResult:
    """Parse raw text into a structured investor analysis result."""
    try:
        import json

        from app.services.investment_scoring import CATEGORY_ORDER, RULES

        data = json.loads(text)

        # Normalize scoring signal values before validation
        if "scoring_signals" in data:
            for category in CATEGORY_ORDER:
                if category in data["scoring_signals"]:
                    cat_data = data["scoring_signals"][category]
                    if "signals" in cat_data:
                        rule_fields = RULES[category]["fields"]
                        normalized_signals = {}
                        for field_name, value in cat_data["signals"].items():
                            if field_name in rule_fields:
                                allowed_values = set(rule_fields[field_name].keys()) | {
                                    "unknown"
                                }
                                if value not in allowed_values:
                                    # Try to normalize common synonyms
                                    value_lower = str(value).lower()
                                    normalized = _normalize_signal_value(
                                        value_lower, allowed_values
                                    )
                                    normalized_signals[field_name] = normalized
                                else:
                                    normalized_signals[field_name] = value
                            else:
                                normalized_signals[field_name] = value
                        cat_data["signals"] = normalized_signals

        result = InvestorAnalysisResult(question=question, **data)
        return result
    except InvalidAnalysisOutputError:
        raise
    except Exception as e:
        raise InvalidAnalysisOutputError(f"Failed to parse analysis: {str(e)}")


def _normalize_signal_value(value: str, allowed_values: set) -> str:
    """Normalize invalid signal values to valid ones using common mappings."""
    # Common synonym mappings
    mappings = {
        # Positive values
        "strong": "scalable",
        "good": "scalable",
        "excellent": "scalable",
        "high": "scalable",
        "yes": "scalable",
        "supported": "scalable",
        "demonstrated": "scalable",
        "proven": "scalable",
        # Partial values
        "moderate": "partial",
        "medium": "partial",
        "some": "partial",
        "limited": "partial",
        "partial": "partial",
        # Negative/unclear values
        "weak": "unclear",
        "poor": "unclear",
        "bad": "unclear",
        "low": "unclear",
        "no": "unclear",
        "none": "unclear",
        "unclear": "unclear",
        "unknown": "unknown",
    }

    if value in mappings:
        mapped = mappings[value]
        if mapped in allowed_values:
            return mapped

    # Default to unknown if no mapping found
    return "unknown"


__all__ = [
    "InvestorAnalysisResult",
    "AnalysisSection",
    "SourceReference",
    "ScoringSignalCategory",
    "ANALYSIS_SECTIONS",
    "INSUFFICIENT_EVIDENCE",
    "InvalidAnalysisOutputError",
    "OverallAssessment",
    "InvestmentRecommendation",
    "validate_investor_analysis",
    "analysis_to_dict",
    "parse_investor_analysis",
]
