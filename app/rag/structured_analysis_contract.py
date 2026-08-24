"""Task 022 - Structured analysis contract for UK angel-investor analysis.

Defines what a valid structured analysis result looks like, and how invalid
model output is rejected:

- InvestorAnalysisResult: the contract the rest of the application expects.
- AnalysisSection: per-category facts / labelled inference / missing
  information, with evidence source references. Empty sections are legal -
  they simply mean the data room carries insufficient evidence.
- OverallAssessment: the only allowed overall values. It is deliberately not
  an investment recommendation and not a score.
- parse_investor_analysis / validate_investor_analysis: reject invalid
  output instead of silently repairing, inventing or discarding it.

No LLM calls and no document searching live in this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Tuple

#: Canonical wording for sections the data room cannot support.
INSUFFICIENT_EVIDENCE = "Insufficient evidence available in the supplied data room."

#: Section names required in every analysis result, in contract order.
ANALYSIS_SECTIONS: Tuple[str, ...] = (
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
)

_SECTION_FIELDS: Tuple[str, ...] = (
    "facts",
    "analysis",
    "missing",
    "source_refs",
)


class OverallAssessment(str, Enum):
    """Allowed overall assessment values - not a verdict and not a score."""

    COMPELLING = "compelling"
    PROMISING = "promising"
    MIXED = "mixed"
    CONCERNING = "concerning"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class InvalidAnalysisOutputError(ValueError):
    """Raised when model output does not conform to the analysis contract."""


@dataclass(frozen=True)
class SourceReference:
    """Reference to one evidence chunk, using the existing identifiers."""

    document: str
    chunk_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.document, str) or not self.document.strip():
            raise ValueError("SourceReference.document must be a non-empty string")
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("SourceReference.chunk_id must be a non-empty string")


@dataclass
class AnalysisSection:
    """One analytical category.

    facts: evidence-supported statements. analysis: labelled inference.
    missing: information absent from the data room. All default to empty;
    an empty section legitimately represents insufficient evidence.
    """

    facts: List[str] = field(default_factory=list)
    analysis: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    source_refs: List[SourceReference] = field(default_factory=list)

    @property
    def is_insufficient(self) -> bool:
        """True when the section carries no supported content at all."""
        return not (self.facts or self.analysis or self.source_refs)


@dataclass
class InvestorAnalysisResult:
    """Structured UK angel-investor analysis result (Task 022 contract)."""

    question: str
    sections: Dict[str, AnalysisSection]
    overall_assessment: OverallAssessment

    def section(self, name: str) -> AnalysisSection:
        if name not in self.sections:
            raise KeyError(name)
        return self.sections[name]


def validate_investor_analysis(result: InvestorAnalysisResult) -> List[str]:
    """Return the contract violations for result; empty list means valid.

    Empty sections are valid: this validator never penalises legitimate
    uncertainty or honest insufficient-evidence answers.
    """
    errors: List[str] = []

    if not isinstance(result.question, str) or not result.question.strip():
        errors.append("question must be a non-empty string")

    if not isinstance(result.overall_assessment, OverallAssessment):
        errors.append(
            "overall_assessment must be one of: %s"
            % ", ".join(member.value for member in OverallAssessment)
        )

    if not isinstance(result.sections, dict):
        errors.append("sections must be a dict keyed by section name")
        return errors

    unknown = sorted(set(result.sections) - set(ANALYSIS_SECTIONS))
    if unknown:
        errors.append("unknown sections: %s" % ", ".join(unknown))

    absent = sorted(set(ANALYSIS_SECTIONS) - set(result.sections))
    if absent:
        errors.append("missing sections: %s" % ", ".join(absent))

    for name in ANALYSIS_SECTIONS:
        if name not in result.sections:
            continue  # absence already reported above
        section = result.sections[name]
        if not isinstance(section, AnalysisSection):
            errors.append("section '%s' must be an AnalysisSection" % name)
            continue
        for field_name in ("facts", "analysis", "missing"):
            value = getattr(section, field_name)
            bad = not isinstance(value, list) or any(
                not isinstance(item, str) or not item.strip() for item in value
            )
            if bad:
                errors.append(
                    "section '%s': '%s' must be a list of non-empty strings"
                    % (name, field_name)
                )
        bad_refs = not isinstance(section.source_refs, list) or any(
            not isinstance(ref, SourceReference) for ref in section.source_refs
        )
        if bad_refs:
            errors.append(
                "section '%s': 'source_refs' must hold SourceReference items" % name
            )

    return errors


def _parse_string_list(name: str, field_name: str, raw: object) -> List[str]:
    if not isinstance(raw, list) or any(
        not isinstance(item, str) or not item.strip() for item in raw
    ):
        raise InvalidAnalysisOutputError(
            "section '%s': '%s' must be a list of non-empty strings"
            % (name, field_name)
        )
    return list(raw)


def _parse_source_refs(name: str, raw: object) -> List[SourceReference]:
    if not isinstance(raw, list):
        raise InvalidAnalysisOutputError(
            "section '%s': 'source_refs' must be a list" % name
        )
    refs: List[SourceReference] = []
    for ref in raw:
        if not isinstance(ref, dict) or set(ref) != {"document", "chunk_id"}:
            raise InvalidAnalysisOutputError(
                "section '%s': each source_ref needs exactly "
                "'document' and 'chunk_id'" % name
            )
        try:
            refs.append(
                SourceReference(document=ref["document"], chunk_id=ref["chunk_id"])
            )
        except ValueError as exc:
            raise InvalidAnalysisOutputError("section '%s': %s" % (name, exc)) from exc
    return refs


def _parse_section(name: str, raw: object) -> AnalysisSection:
    if not isinstance(raw, dict):
        raise InvalidAnalysisOutputError("section '%s' must be a JSON object" % name)
    unexpected = sorted(set(raw) - set(_SECTION_FIELDS))
    if unexpected:
        raise InvalidAnalysisOutputError(
            "section '%s' has unexpected fields: %s" % (name, ", ".join(unexpected))
        )
    return AnalysisSection(
        facts=_parse_string_list(name, "facts", raw.get("facts", [])),
        analysis=_parse_string_list(name, "analysis", raw.get("analysis", [])),
        missing=_parse_string_list(name, "missing", raw.get("missing", [])),
        source_refs=_parse_source_refs(name, raw.get("source_refs", [])),
    )


def parse_investor_analysis(raw_output: str, question: str) -> InvestorAnalysisResult:
    """Parse and validate model JSON output against the contract.

    Raises:
        InvalidAnalysisOutputError: whenever the output is invalid. Invalid
            output is rejected - never silently repaired, invented or dropped.
    """
    if not isinstance(raw_output, str):
        raise InvalidAnalysisOutputError("raw_output must be a string")
    try:
        payload = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise InvalidAnalysisOutputError("output is not valid JSON: %s" % exc) from exc

    if not isinstance(payload, dict):
        raise InvalidAnalysisOutputError("top-level JSON value must be an object")

    unexpected = sorted(set(payload) - set(ANALYSIS_SECTIONS) - {"overall_assessment"})
    if unexpected:
        raise InvalidAnalysisOutputError(
            "unexpected top-level fields: %s" % ", ".join(unexpected)
        )

    raw_assessment = payload.get("overall_assessment")
    try:
        overall = OverallAssessment(raw_assessment)
    except ValueError as exc:
        raise InvalidAnalysisOutputError(
            "overall_assessment must be one of: %s (got %r)"
            % (
                ", ".join(m.value for m in OverallAssessment),
                raw_assessment,
            )
        ) from exc

    sections: Dict[str, AnalysisSection] = {}
    for name in ANALYSIS_SECTIONS:
        if name not in payload:
            raise InvalidAnalysisOutputError("missing required section: '%s'" % name)
        sections[name] = _parse_section(name, payload[name])

    result = InvestorAnalysisResult(
        question=question,
        sections=sections,
        overall_assessment=overall,
    )
    errors = validate_investor_analysis(result)
    if errors:
        raise InvalidAnalysisOutputError("; ".join(errors))
    return result


def analysis_to_dict(result: InvestorAnalysisResult) -> Dict[str, object]:
    """Serialise a result back to the wire format (deterministic)."""
    payload: Dict[str, object] = {}
    for name in ANALYSIS_SECTIONS:
        section = result.sections[name]
        payload[name] = {
            "facts": list(section.facts),
            "analysis": list(section.analysis),
            "missing": list(section.missing),
            "source_refs": [
                {"document": ref.document, "chunk_id": ref.chunk_id}
                for ref in section.source_refs
            ],
        }
    payload["overall_assessment"] = result.overall_assessment.value
    return payload
