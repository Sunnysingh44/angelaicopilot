"""Investment Memo Builder (Task 025, extended TASK 028).

Orchestration and presentation layer that combines the outputs of the
existing Angel Investor Copilot pipeline -- investor analysis, evidence
collection, red flag detection and investment scoring -- into one
structured :class:`InvestmentMemo` plus a deterministic Markdown
representation.

This module deliberately does **not**:

* parse documents,
* generate embeddings,
* query Qdrant (or any vector store),
* call Ollama (or any LLM),
* recalculate investment scores,
* detect red flags on its own,
* write anything to disk.

It only validates, arranges, preserves and presents data that has already
been produced upstream.  No facts, evidence or citations are ever
invented: anything that is unavailable upstream stays absent.

TASK 028 extensions (backwards compatible):

* the memo carries the canonical analysis's prose blocks --
  ``opportunities``, ``due_diligence_gaps``, ``seis_eis`` and
  ``evidence_quality`` -- and renders them as dedicated sections;
* when no investment score exists *and* the caller recorded why
  (``score_note``), the rendered memo states honestly that the score and
  recommendation are not available and why -- never a fabricated value,
  never a silently omitted section.  Callers that do not pass a note keep
  the previous omit-when-empty behaviour unchanged.

The builder accepts the existing pipeline objects directly.  Canonical
memo value types are provided for callers that do not have the upstream
objects at hand; any object (or mapping) exposing the same attribute
names is accepted and coerced without touching the originals.

If ``app.services.investment_scoring`` exposes its own recommendation
band constants, import them here instead of the local ones so the bands
stay defined in a single place.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "DO_NOT_PROCEED",
    "FURTHER_INVESTIGATION",
    "HIGH_RISK",
    "RECOMMENDATION_BANDS",
    "STRONG_INTEREST",
    "EvidenceItem",
    "InvalidMemoInputError",
    "InvestmentMemo",
    "RedFlag",
    "ScoreComponent",
    "build_investment_memo",
    "recommendation_for_score",
    "render_memo_markdown",
]

#: Known red flag severities, normalised to lower case.
VALID_SEVERITIES: frozenset[str] = frozenset({"critical", "high", "medium", "low"})

# ---------------------------------------------------------------------------
# Recommendation bands
# ---------------------------------------------------------------------------

STRONG_INTEREST = "Strong Interest"
FURTHER_INVESTIGATION = "Further Investigation"
HIGH_RISK = "High Risk"
DO_NOT_PROCEED = "Do Not Proceed"

#: ``(minimum_score, band)`` evaluated top down; the first match wins.
RECOMMENDATION_BANDS: tuple[tuple[float, str], ...] = (
    (80.0, STRONG_INTEREST),
    (60.0, FURTHER_INVESTIGATION),
    (40.0, HIGH_RISK),
)

DEFAULT_RECOMMENDATION = DO_NOT_PROCEED


class InvalidMemoInputError(ValueError):
    """Raised when the memo builder receives clearly invalid input."""


def recommendation_for_score(score: object) -> str:
    """Map an upstream investment score onto a recommendation band.

    Bands (inclusive lower bounds):

    * ``score >= 80``            -> ``"Strong Interest"``
    * ``60 <= score < 80``       -> ``"Further Investigation"``
    * ``40 <= score < 60``       -> ``"High Risk"``
    * ``score < 40``             -> ``"Do Not Proceed"``

    The score is only classified, never altered.
    """
    value = _finite_number(score, "score")
    for threshold, band in RECOMMENDATION_BANDS:
        if value >= threshold:
            return band
    return DEFAULT_RECOMMENDATION


# ---------------------------------------------------------------------------
# Memo value types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceItem:
    """A single evidence item with full provenance preserved."""

    id: str
    claim: str
    source_document: str
    source_location: str
    confidence: float | None = None
    excerpt: str | None = None


@dataclass(frozen=True)
class RedFlag:
    """A red flag detected upstream; the builder never detects its own."""

    id: str
    severity: str
    category: str
    description: str
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScoreComponent:
    """One dimension of the upstream score breakdown."""

    dimension: str
    weight: float
    score: float
    rationale: str | None = None


@dataclass(frozen=True)
class InvestmentMemo:
    """Structured investment memo; tolerant of partial pipeline results.

    Every field mirrors the data supplied by the caller.  Fields without
    upstream data stay empty/``None`` -- the builder never fills gaps
    with invented content.

    TASK 028 fields (all optional, defaults keep existing construction
    working):

    * ``opportunities`` / ``due_diligence_gaps`` / ``seis_eis`` /
      ``evidence_quality`` -- prose blocks from the canonical analysis;
    * ``score_note`` -- why no score exists (when applicable); rendered
      as an honest "not available" statement rather than a fabricated or
      silently omitted score.
    """

    company_name: str | None
    executive_summary: str | None
    investment_thesis: str | None
    strengths: tuple[str, ...]
    risks: tuple[str, ...]
    red_flags: tuple[RedFlag, ...]
    key_questions: tuple[str, ...]
    evidence: tuple[EvidenceItem, ...]
    investment_score: float | None
    score_breakdown: tuple[ScoreComponent, ...]
    recommendation: str | None
    generated_at: datetime
    opportunities: tuple[str, ...] = ()
    due_diligence_gaps: tuple[str, ...] = ()
    seis_eis: tuple[str, ...] = ()
    evidence_quality: tuple[str, ...] = ()
    score_note: str | None = None


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_investment_memo(
    *,
    analysis: object | None = None,
    company_name: str | None = None,
    investment_thesis: str | None = None,
    strengths: Sequence[str] = (),
    risks: Sequence[str] = (),
    red_flags: Sequence[object] = (),
    key_questions: Sequence[str] = (),
    evidence: Sequence[object] = (),
    investment_score: float | None = None,
    score_breakdown: Sequence[object] = (),
    scoring: object | None = None,
    generated_at: datetime | None = None,
    opportunities: Sequence[str] = (),
    due_diligence_gaps: Sequence[str] = (),
    seis_eis: Sequence[str] = (),
    evidence_quality: Sequence[str] = (),
    score_note: str | None = None,
) -> InvestmentMemo:
    """Combine existing pipeline outputs into an :class:`InvestmentMemo`.

    Pure orchestration: nothing is parsed, embedded, retrieved, scored,
    red-flagged, generated by an LLM or written to disk here.

    ``analysis`` and ``scoring`` may be the existing result objects from
    the investor-analysis and scoring services; missing flat arguments
    are then read from them (explicit arguments always win).  Evidence
    and red flags are passed as the sequences already collected
    upstream.  Canonical instances pass through unchanged; compatible
    objects/mappings are coerced and validated.

    ``generated_at`` defaults to the current UTC time; pass an explicit
    value for reproducible output.  Naive datetimes are assumed UTC.

    ``score_note`` (TASK 028) records *why* no score exists; when set and
    no score is available, the rendered memo states so honestly.  When
    unset, behaviour is identical to Task 025.

    Raises:
        InvalidMemoInputError: For clearly invalid inputs (bad score,
            non-string lists, malformed evidence/red flags, ...).
    """
    if analysis is not None:
        if company_name is None:
            company_name = _read(analysis, "company_name")
        if investment_thesis is None:
            investment_thesis = _read_first(analysis, ("investment_thesis", "thesis"))
        if not strengths:
            strengths = _read_first(analysis, ("strengths", "key_strengths")) or ()
        if not risks:
            risks = _read_first(analysis, ("risks", "key_risks")) or ()
        if not key_questions:
            key_questions = _read_first(analysis, ("key_questions", "questions")) or ()

    if scoring is not None and investment_score is None:
        investment_score = _read_first(
            scoring, ("overall_score", "score", "overall", "total_score")
        )
    if scoring is not None and not score_breakdown:
        score_breakdown = (
            _read_first(scoring, ("breakdown", "components", "score_breakdown")) or ()
        )

    if company_name is not None:
        company_name = _require_nonempty_str(company_name, "company_name")
    if investment_thesis is not None:
        investment_thesis = _require_nonempty_str(
            investment_thesis, "investment_thesis"
        )

    score: float | None = (
        None if investment_score is None else _validate_overall_score(investment_score)
    )
    recommendation = None if score is None else recommendation_for_score(score)

    strengths_tuple = _validate_str_tuple(strengths, "strengths")
    risks_tuple = _validate_str_tuple(risks, "risks")
    key_questions_tuple = _validate_str_tuple(key_questions, "key_questions")
    evidence_items = _as_tuple(evidence, "evidence")
    opportunities_tuple = _validate_str_tuple(opportunities, "opportunities")
    dd_gaps_tuple = _validate_str_tuple(due_diligence_gaps, "due_diligence_gaps")
    seis_eis_tuple = _validate_str_tuple(seis_eis, "seis_eis")
    evidence_quality_tuple = _validate_str_tuple(evidence_quality, "evidence_quality")
    evidence_tuple = tuple(
        _coerce_evidence(item, index) for index, item in enumerate(evidence_items)
    )
    red_flags_tuple = tuple(
        _coerce_red_flag(item, index)
        for index, item in enumerate(_as_tuple(red_flags, "red_flags"))
    )
    breakdown_tuple = tuple(
        _coerce_score_component(item, index)
        for index, item in enumerate(_as_tuple(score_breakdown, "score_breakdown"))
    )

    generated_at = _validate_generated_at(generated_at)

    note: str | None = (
        score_note.strip()
        if isinstance(score_note, str) and score_note.strip()
        else None
    )

    return InvestmentMemo(
        company_name=company_name,
        executive_summary=_compose_executive_summary(
            company_name=company_name,
            strengths=strengths_tuple,
            risks=risks_tuple,
            score=score,
            recommendation=recommendation,
            score_note=note,
        ),
        investment_thesis=investment_thesis,
        strengths=strengths_tuple,
        risks=risks_tuple,
        red_flags=red_flags_tuple,
        key_questions=key_questions_tuple,
        evidence=evidence_tuple,
        investment_score=score,
        score_breakdown=breakdown_tuple,
        recommendation=recommendation,
        generated_at=generated_at,
        opportunities=opportunities_tuple,
        due_diligence_gaps=dd_gaps_tuple,
        seis_eis=seis_eis_tuple,
        evidence_quality=evidence_quality_tuple,
        score_note=note,
    )


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def render_memo_markdown(memo: InvestmentMemo) -> str:
    """Render ``memo`` as clean, deterministic Markdown.

    Only sections with useful data are included.  The output is derived
    entirely from the memo's fields, so identical memos always render to
    identical strings.  The Markdown string is returned; nothing is
    written to disk (file export is handled by a later task).

    TASK 028: when no score exists but ``memo.score_note`` records why,
    honest "Not available" statements are rendered for the Investment
    Score and Recommendation sections; with no note the sections are
    omitted exactly as in Task 025.
    """
    sections: list[str] = ["# Investment Memo"]

    if memo.company_name:
        sections.append(f"## Company\n\n{memo.company_name}")

    if memo.executive_summary:
        sections.append(f"## Executive Summary\n\n{memo.executive_summary}")

    if memo.investment_thesis:
        sections.append(f"## Investment Thesis\n\n{memo.investment_thesis}")

    if memo.strengths:
        body = "\n".join(f"- {item}" for item in memo.strengths)
        sections.append(f"## Key Strengths\n\n{body}")

    if memo.risks:
        body = "\n".join(f"- {item}" for item in memo.risks)
        sections.append(f"## Risks\n\n{body}")

    if memo.red_flags:
        lines: list[str] = []
        for flag in memo.red_flags:
            lines.append(
                f"- **[{flag.severity.upper()}] {flag.category}** - {flag.description}"
            )
            if flag.evidence_ids:
                lines.append(f"  - Linked evidence: {', '.join(flag.evidence_ids)}")
        sections.append("## Red Flags\n\n" + "\n".join(lines))

    if memo.key_questions:
        lines = [
            f"{index}. {question}"
            for index, question in enumerate(memo.key_questions, start=1)
        ]
        sections.append("## Key Questions\n\n" + "\n".join(lines))

    if memo.evidence:
        lines = []
        for item in memo.evidence:
            lines.append(f"- **[{item.id}]** {item.claim}")
            provenance = f"Source: {item.source_document} - {item.source_location}"
            if item.confidence is not None:
                provenance += f" (confidence {item.confidence:.2f})"
            lines.append(f"  - {provenance}")
            if item.excerpt:
                lines.append(f'  - Excerpt: "{item.excerpt}"')
        sections.append("## Evidence\n\n" + "\n".join(lines))

    if memo.investment_score is not None:
        sections.append(
            f"## Investment Score\n\nOverall: {memo.investment_score:g} / 100"
        )
    elif memo.score_note:
        sections.append(
            "## Investment Score\n\n"
            f"Not available - {memo.score_note}. No score was fabricated: "
            "the deterministic scoring engine declined to score on "
            "insufficient evidence."
        )

    if memo.score_breakdown:
        rows = [
            "| Dimension | Weight | Score | Rationale |",
            "| --- | --- | --- | --- |",
        ]
        for component in memo.score_breakdown:
            rationale = component.rationale or "-"
            rows.append(
                f"| {component.dimension} | {component.weight:.0%} "
                f"| {component.score:g} | {rationale} |"
            )
        sections.append("## Score Breakdown\n\n" + "\n".join(rows))

    if memo.recommendation is not None:
        body = f"**{memo.recommendation}**"
        if memo.investment_score is not None:
            body += (
                f"\n\nDerived from the upstream score of "
                f"{memo.investment_score:g}/100. The score was passed "
                "through unchanged; this builder does not recalculate it."
            )
        sections.append(f"## Recommendation\n\n{body}")
    elif memo.score_note:
        sections.append(
            "## Recommendation\n\n"
            "Not available - no investment score was produced, so no "
            "recommendation band can be assigned. This is an honest "
            "result: the evidence was insufficient to recommend."
        )

    if memo.opportunities:
        body = "\n".join(f"- {item}" for item in memo.opportunities)
        sections.append(f"## Key Opportunities\n\n{body}")

    if memo.due_diligence_gaps:
        body = "\n".join(f"- {item}" for item in memo.due_diligence_gaps)
        sections.append(f"## Due Diligence Gaps\n\n{body}")

    if memo.seis_eis:
        body = "\n".join(f"- {item}" for item in memo.seis_eis)
        sections.append(
            "## SEIS/EIS\n\n"
            + body
            + "\n\n_No definitive SEIS/EIS eligibility conclusion is made; "
            "professional legal/tax confirmation is required._"
        )

    if memo.evidence_quality:
        body = "\n".join(f"- {item}" for item in memo.evidence_quality)
        sections.append(f"## Evidence Quality\n\n{body}")

    stamp = memo.generated_at.isoformat().replace("+00:00", "Z")
    sections.append(
        f"_Generated at {stamp}. Deterministic composition; no LLM was "
        "invoked and no files were written._"
    )

    return "\n\n".join(sections) + "\n"


# ---------------------------------------------------------------------------
# Executive summary (deterministic, no LLM, no invented facts)
# ---------------------------------------------------------------------------


def _compose_executive_summary(
    *,
    company_name: str | None,
    strengths: tuple[str, ...],
    risks: tuple[str, ...],
    score: float | None,
    recommendation: str | None,
    score_note: str | None = None,
) -> str | None:
    """Build a concise summary from the supplied data only.

    Returns ``None`` when there is nothing factual to summarise.
    When ``score_note`` is supplied it is used to explain an absent or
    partial score honestly; without it the Task 025 wording is kept.
    """
    sentences: list[str] = []
    subject = company_name if company_name else "The target company"

    if score is not None and recommendation is not None:
        sentences.append(
            f"{subject} received an investment score of {score:g}/100, "
            f'placing the opportunity in the "{recommendation}" band.'
        )
        if score_note:
            sentences.append(f"Note: {score_note}.")
    elif company_name:
        if score_note:
            sentences.append(
                f"{company_name} has been through the analysis pipeline, but "
                f"no investment score is available: {score_note}."
            )
        else:
            sentences.append(
                f"{company_name} has been through the analysis pipeline, but "
                "no investment score was supplied."
            )

    if strengths:
        sentences.append(f"Key strengths include {_join_english(strengths[:3])}.")
    if risks:
        sentences.append(f"The most important risks are {_join_english(risks[:3])}.")
    if recommendation is not None:
        sentences.append(f"Recommendation: {recommendation}.")

    if not sentences:
        return None
    return " ".join(sentences)


def _join_english(items: Sequence[str]) -> str:
    """Join items deterministically: ``A; B; and C``."""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return "; ".join(items[:-1]) + f"; and {items[-1]}"


# ---------------------------------------------------------------------------
# Validation / coercion helpers (orchestration only -- no analysis logic)
# ---------------------------------------------------------------------------


def _read(source: object, name: str, default: Any = None) -> Any:
    """Read an attribute from an object or a key from a mapping."""
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _read_first(source: object, names: Sequence[str]) -> Any:
    """Return the first non-``None`` value among ``names``."""
    for name in names:
        value = _read(source, name)
        if value is not None:
            return value
    return None


def _require_nonempty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidMemoInputError(f"{field_name} must be a non-empty string.")
    return value


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidMemoInputError(f"{label} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise InvalidMemoInputError(f"{label} must be a finite number.")
    return number


def _validate_overall_score(score: object) -> float:
    value = _finite_number(score, "investment_score")
    if value < 0 or value > 100:
        msg = "investment_score must be within the 0-100 range."
        raise InvalidMemoInputError(msg)
    return value


def _validate_generated_at(generated_at: datetime | None) -> datetime:
    if generated_at is None:
        return datetime.now(timezone.utc)
    if not isinstance(generated_at, datetime):
        raise InvalidMemoInputError("generated_at must be a datetime.")
    if generated_at.tzinfo is None:
        return generated_at.replace(tzinfo=timezone.utc)
    return generated_at


def _as_tuple(values: object, field_name: str) -> tuple[object, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)):
        msg = f"{field_name} must be a sequence, not a string."
        raise InvalidMemoInputError(msg)
    if isinstance(values, Iterable):
        return tuple(values)
    raise InvalidMemoInputError(f"{field_name} must be a sequence.")


def _validate_str_tuple(values: object, field_name: str) -> tuple[str, ...]:
    items = _as_tuple(values, field_name)
    return tuple(
        _require_nonempty_str(item, f"{field_name}[{index}]")
        for index, item in enumerate(items)
    )


def _coerce_evidence(item: object, position: int) -> EvidenceItem:
    """Pass canonical items through; coerce and validate the rest.

    Provenance (source document, location, confidence, excerpt) is
    preserved -- never flattened, fabricated or discarded.
    """
    if isinstance(item, EvidenceItem):
        return item
    label = f"evidence[{position}]"
    item_id = _require_nonempty_str(_read(item, "id"), f"{label}.id")
    claim = _require_nonempty_str(_read(item, "claim"), f"{label}.claim")
    source_document = _require_nonempty_str(
        _read(item, "source_document"), f"{label}.source_document"
    )
    source_location = _require_nonempty_str(
        _read(item, "source_location"), f"{label}.source_location"
    )
    confidence = _read(item, "confidence")
    if confidence is not None:
        confidence = _finite_number(confidence, f"{label}.confidence")
    excerpt = _read(item, "excerpt")
    if excerpt is not None and not isinstance(excerpt, str):
        raise InvalidMemoInputError(f"{label}.excerpt must be a string or None.")
    return EvidenceItem(
        id=item_id,
        claim=claim,
        source_document=source_document,
        source_location=source_location,
        confidence=confidence,
        excerpt=excerpt,
    )


def _coerce_red_flag(item: object, position: int) -> RedFlag:
    """Pass canonical flags through; coerce and validate the rest."""
    if isinstance(item, RedFlag):
        return item
    label = f"red_flags[{position}]"
    flag_id = _require_nonempty_str(_read(item, "id"), f"{label}.id")
    severity_raw = _read(item, "severity")
    if (
        not isinstance(severity_raw, str)
        or severity_raw.strip().lower() not in VALID_SEVERITIES
    ):
        raise InvalidMemoInputError(
            f"{label}.severity must be one of: critical, high, medium, low."
        )
    category = _require_nonempty_str(_read(item, "category"), f"{label}.category")
    description = _require_nonempty_str(
        _read(item, "description"), f"{label}.description"
    )
    raw_ids = _read(item, "evidence_ids")
    if raw_ids is None:
        evidence_ids: tuple[str, ...] = ()
    elif isinstance(raw_ids, str):
        evidence_ids = (raw_ids,)
    else:
        evidence_ids = tuple(
            _require_nonempty_str(raw_id, f"{label}.evidence_ids")
            for raw_id in _as_tuple(raw_ids, f"{label}.evidence_ids")
        )
    return RedFlag(
        id=flag_id,
        severity=severity_raw.strip().lower(),
        category=category,
        description=description,
        evidence_ids=evidence_ids,
    )


def _coerce_score_component(item: object, position: int) -> ScoreComponent:
    """Pass canonical components through; coerce and validate the rest."""
    if isinstance(item, ScoreComponent):
        return item
    label = f"score_breakdown[{position}]"
    dimension = _require_nonempty_str(_read(item, "dimension"), f"{label}.dimension")
    weight = _finite_number(_read(item, "weight"), f"{label}.weight")
    if weight < 0 or weight > 1:
        raise InvalidMemoInputError(f"{label}.weight must be within 0-1.")
    component_score = _finite_number(_read(item, "score"), f"{label}.score")
    if component_score < 0:
        raise InvalidMemoInputError(f"{label}.score must be >= 0.")
    rationale = _read(item, "rationale")
    if rationale is not None and not isinstance(rationale, str):
        raise InvalidMemoInputError(f"{label}.rationale must be a string or None.")
    return ScoreComponent(
        dimension=dimension,
        weight=weight,
        score=component_score,
        rationale=rationale,
    )
