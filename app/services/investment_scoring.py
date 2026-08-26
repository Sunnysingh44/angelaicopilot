"""Investment Scoring Engine (TASK 024).

Deterministic scoring of the *validated Investment Analysis* produced by the
Investment Analysis Engine (Task 023). One pure function, stdlib only:

    score_investment_analysis(analysis: dict) -> dict

Hard guarantees (asserted by tests/unit/test_investment_scoring.py):
  * Same input => identical output. No randomness, no clock, no I/O.
  * No LLM / Ollama, no RAG, no Qdrant, no SQLite, no filesystem, no network.
  * No investment recommendation — the output is an analytical metric only.
  * Insufficient evidence => score None + status "insufficient_evidence",
    never zero. Coverage reports the scored share of the framework weight and
    the overall score is normalised to the scored weight.

Rounding convention (single consistent rule):
  * category scores: integers 0-10
  * weighted contributions: 2 decimal places, half-up
  * overall score: 1 decimal place, half-up
"""

from __future__ import annotations

import math

SCORING_VERSION = "1.0"

CATEGORY_ORDER = (
    "team",
    "market",
    "product",
    "traction",
    "business_model",
    "financials",
    "competitive_position",
    "valuation",
    "risks",
    "investment_readiness",
)

# Explicit weights, in percent. Must total exactly 100.
CATEGORY_WEIGHTS = {
    "team": 15,
    "market": 15,
    "product": 10,
    "traction": 15,
    "business_model": 10,
    "financials": 10,
    "competitive_position": 10,
    "valuation": 5,
    "risks": 5,
    "investment_readiness": 5,
}

CATEGORY_LABELS = {
    "team": "Team",
    "market": "Market",
    "product": "Product / Solution",
    "traction": "Traction",
    "business_model": "Business Model",
    "financials": "Financials",
    "competitive_position": "Competitive Position",
    "valuation": "Valuation",
    "risks": "Risks",
    "investment_readiness": "Investment Readiness",
}

STATUS_SCORED = "scored"
STATUS_INSUFFICIENT = "insufficient_evidence"


class ScoringError(ValueError):
    """Raised for invalid weights or invalid Investment Analysis input."""


def _e(delta, label):
    return (delta, label)


# Explicit rule tables. score = clamp(base 5 + sum of matching deltas, 0, 10).
# "unknown" never adds or removes points; too many unknown core fields make
# the category insufficient_evidence (never zero). Forecast fields carry a
# delta of 0 by design: forecasts are NOT traction and NOT actual financials.
RULES = {
    "team": {
        "base": 5,
        "core": [
            "relevant_founder_experience",
            "domain_expertise",
            "complementary_skills",
            "execution_capability",
        ],
        "max_unknown_core": 1,
        "fields": {
            "relevant_founder_experience": {
                "extensive": _e(2, "extensive relevant founder experience"),
                "moderate": _e(1, "moderate relevant founder experience"),
                "limited": _e(-1, "limited relevant founder experience"),
                "none": _e(-3, "no relevant founder experience evidenced"),
            },
            "domain_expertise": {
                "direct": _e(1, "direct domain expertise"),
                "adjacent": _e(0, "adjacent domain expertise"),
                "none": _e(-1, "no domain expertise evidenced"),
            },
            "complementary_skills": {
                "complementary": _e(1, "complementary skill set across founders"),
                "partial": _e(0, "partially complementary skill set"),
                "overlapping": _e(-1, "overlapping skills with gaps"),
            },
            "execution_capability": {
                "demonstrated": _e(2, "demonstrated execution capability"),
                "partial": _e(1, "partial evidence of execution capability"),
                "unproven": _e(-1, "execution capability unproven"),
            },
            "material_gaps": {
                "none": _e(0, "no material team gaps disclosed"),
                "minor": _e(-1, "minor team gap disclosed"),
                "material": _e(-2, "material team gap disclosed"),
            },
        },
        "field_labels": {
            "relevant_founder_experience": "relevant founder experience",
            "domain_expertise": "domain expertise",
            "complementary_skills": "complementary skills",
            "execution_capability": "execution capability",
            "material_gaps": "material team gaps",
        },
    },
    "market": {
        "base": 5,
        "core": ["market_size_evidence", "market_growth", "customer_demand_evidence"],
        "max_unknown_core": 1,
        "fields": {
            "market_size_evidence": {
                "quantified": _e(2, "market size quantified with cited evidence"),
                "indicative": _e(1, "indicative market sizing"),
                "asserted_only": _e(-1, "market size asserted without evidence"),
            },
            "market_growth": {
                "high": _e(2, "high market growth evidenced"),
                "moderate": _e(1, "moderate market growth evidenced"),
                "flat": _e(0, "flat market growth"),
                "declining": _e(-2, "declining market evidenced"),
            },
            "customer_demand_evidence": {
                "demonstrated": _e(2, "customer demand demonstrated"),
                "indicative": _e(1, "indicative signals of customer demand"),
                "asserted_only": _e(-1, "demand asserted without evidence"),
            },
            "addressable_opportunity": {
                "large": _e(1, "large addressable opportunity for the company"),
                "moderate": _e(0, "moderate addressable opportunity"),
                "small": _e(-2, "small addressable opportunity"),
                "unclear": _e(-1, "addressable opportunity unclear"),
            },
        },
        "field_labels": {
            "market_size_evidence": "market size evidence",
            "market_growth": "market growth",
            "customer_demand_evidence": "customer demand evidence",
            "addressable_opportunity": "addressable opportunity",
        },
    },
    "product": {
        "base": 5,
        "core": ["problem_clarity", "solution_strength", "product_maturity"],
        "max_unknown_core": 1,
        "fields": {
            "problem_clarity": {
                "clear": _e(1, "problem clearly defined"),
                "partial": _e(0, "problem partially defined"),
                "unclear": _e(-2, "problem definition unclear"),
            },
            "solution_strength": {
                "strong": _e(2, "solution strong relative to the problem"),
                "adequate": _e(1, "solution adequate"),
                "weak": _e(-2, "solution weak relative to the problem"),
            },
            "differentiation": {
                "clear": _e(2, "clear differentiation evidenced"),
                "partial": _e(1, "partial differentiation"),
                "unclear": _e(-1, "differentiation unclear"),
            },
            "product_maturity": {
                "live": _e(2, "product live in production"),
                "beta": _e(1, "product in beta"),
                "prototype": _e(0, "prototype stage"),
                "concept": _e(-2, "concept stage only"),
            },
            "customer_value_evidence": {
                "demonstrated": _e(1, "customer value evidenced"),
                "indicative": _e(0, "indicative customer value signals"),
                "none": _e(-1, "no customer value evidence"),
            },
        },
        "field_labels": {
            "problem_clarity": "problem clarity",
            "solution_strength": "solution strength",
            "differentiation": "differentiation",
            "product_maturity": "product maturity",
            "customer_value_evidence": "customer value evidence",
        },
    },
    "traction": {
        "base": 5,
        "core": ["revenue_evidence", "customer_growth", "retention_evidence"],
        "max_unknown_core": 1,
        "fields": {
            "revenue_evidence": {
                "growing": _e(3, "historical revenue growing"),
                "stable": _e(1, "historical revenue stable"),
                "pre_revenue": _e(-2, "pre-revenue (established fact)"),
            },
            "customer_base": {
                "substantial": _e(1, "substantial customer base"),
                "early": _e(0, "early customer base"),
                "none": _e(-1, "no customers yet"),
            },
            "customer_growth": {
                "strong": _e(2, "strong customer growth"),
                "moderate": _e(1, "moderate customer growth"),
                "flat": _e(-1, "flat customer growth"),
                "declining": _e(-2, "declining customer base"),
            },
            "retention_evidence": {
                "strong": _e(1, "strong retention evidenced"),
                "moderate": _e(0, "moderate retention evidenced"),
                "weak": _e(-2, "weak retention evidenced"),
            },
            "other_traction": {
                "multiple": _e(
                    1, "multiple measurable traction signals (pilots/partnerships)"
                ),
                "some": _e(0, "some measurable traction signals"),
                "none": _e(-1, "no additional traction signals"),
            },
            "revenue_forecasts": {
                "grounded": _e(
                    0, "revenue forecasts noted - excluded (forecasts are not traction)"
                ),
                "optimistic": _e(
                    0, "revenue forecasts noted - excluded (forecasts are not traction)"
                ),
                "none": _e(0, "no forecasts relied upon"),
            },
        },
        "field_labels": {
            "revenue_evidence": "historical revenue evidence",
            "customer_base": "customer base",
            "customer_growth": "customer growth",
            "retention_evidence": "retention evidence",
            "other_traction": "other measurable traction",
            "revenue_forecasts": "revenue forecasts (excluded by rule)",
        },
    },
    "business_model": {
        "base": 5,
        "core": ["revenue_model_clarity", "pricing_evidence", "scalability"],
        "max_unknown_core": 1,
        "fields": {
            "revenue_model_clarity": {
                "clear": _e(2, "revenue model clearly defined"),
                "partial": _e(1, "revenue model partially defined"),
                "unclear": _e(-2, "revenue model unclear"),
            },
            "pricing_evidence": {
                "defined": _e(1, "pricing defined and evidenced"),
                "indicative": _e(0, "indicative pricing only"),
                "undefined": _e(-1, "pricing undefined"),
            },
            "margin_evidence": {
                "healthy": _e(1, "healthy margins evidenced"),
                "thin": _e(-1, "thin margins evidenced"),
                "undisclosed": _e(0, "margins not disclosed"),
            },
            "scalability": {
                "scalable": _e(2, "model scalable"),
                "partial": _e(1, "partially scalable"),
                "unclear": _e(-1, "scalability unclear"),
            },
            "repeatability": {
                "repeatable": _e(1, "repeatable revenue pattern"),
                "partial": _e(0, "partially repeatable"),
                "unclear": _e(-1, "repeatability unclear"),
            },
            "unit_economics": {
                "positive": _e(1, "positive customer economics evidenced"),
                "unproven": _e(0, "customer economics unproven"),
                "negative": _e(-2, "negative customer economics evidenced"),
            },
        },
        "field_labels": {
            "revenue_model_clarity": "revenue model clarity",
            "pricing_evidence": "pricing evidence",
            "margin_evidence": "margin evidence",
            "scalability": "scalability",
            "repeatability": "repeatability",
            "unit_economics": "unit economics",
        },
    },
    "financials": {
        "base": 5,
        "core": ["actual_revenue_history", "cash_runway", "financial_controls"],
        "max_unknown_core": 1,
        "fields": {
            "actual_revenue_history": {
                "growing": _e(2, "actual historical revenue growing"),
                "flat": _e(1, "actual historical revenue flat"),
                "pre_revenue": _e(-1, "no actual revenue history (pre-revenue)"),
            },
            "profitability_path": {
                "profitable": _e(2, "profitable"),
                "controlled_burn": _e(1, "controlled burn"),
                "heavy_burn": _e(-2, "heavy burn relative to progress"),
            },
            "cash_runway": {
                "comfortable": _e(2, "comfortable cash runway"),
                "adequate": _e(1, "adequate cash runway"),
                "tight": _e(-2, "tight cash runway"),
            },
            "financial_controls": {
                "in_place": _e(1, "financial controls in place"),
                "basic": _e(0, "basic financial controls"),
                "absent": _e(-2, "financial controls absent"),
            },
            "forecast_quality": {
                "grounded": _e(1, "forecasts grounded in actuals"),
                "optimistic": _e(
                    0, "forecasts optimistic - assessed separately from actuals"
                ),
                "unsupported": _e(-1, "forecasts unsupported by actuals"),
            },
        },
        "field_labels": {
            "actual_revenue_history": "actual revenue history",
            "profitability_path": "profitability path",
            "cash_runway": "cash position & runway",
            "financial_controls": "financial controls",
            "forecast_quality": "forecast quality (distinct from actuals)",
        },
    },
    "competitive_position": {
        "base": 5,
        "core": ["differentiation", "barriers_to_entry", "defensibility"],
        "max_unknown_core": 1,
        "fields": {
            "competitor_mapping": {
                "mapped": _e(1, "competitors mapped in the analysis"),
                "partial": _e(0, "competitor mapping partial"),
                "unclear": _e(-1, "competitive landscape unclear"),
            },
            "differentiation": {
                "clear": _e(2, "clear differentiation vs competitors"),
                "partial": _e(1, "partial differentiation"),
                "unclear": _e(-2, "differentiation vs competitors unclear"),
            },
            "barriers_to_entry": {
                "strong": _e(2, "strong barriers to entry"),
                "moderate": _e(1, "moderate barriers to entry"),
                "weak": _e(-1, "weak barriers to entry"),
            },
            "ip_position": {
                "protected": _e(1, "IP protected"),
                "pending": _e(0, "IP pending"),
                "none": _e(-1, "no IP protection"),
            },
            "defensibility": {
                "strong": _e(2, "strong defensibility"),
                "moderate": _e(1, "moderate defensibility"),
                "weak": _e(-1, "weak defensibility"),
            },
        },
        "field_labels": {
            "competitor_mapping": "competitor mapping",
            "differentiation": "differentiation",
            "barriers_to_entry": "barriers to entry",
            "ip_position": "IP position",
            "defensibility": "defensibility",
        },
    },
    "valuation": {
        "base": 5,
        "core": ["terms_stated", "rationale_provided", "valuation_vs_traction"],
        "max_unknown_core": 1,
        "fields": {
            "terms_stated": {
                "full": _e(1, "valuation, raise and equity fully stated"),
                "partial": _e(0, "terms only partially stated"),
                "absent": _e(-2, "terms not stated"),
            },
            "rationale_provided": {
                "grounded": _e(
                    2, "valuation rationale grounded in disclosed company facts"
                ),
                "asserted_only": _e(0, "rationale asserted without support"),
                "none": _e(-2, "no valuation rationale provided"),
            },
            "valuation_vs_traction": {
                "aligned": _e(
                    2, "valuation aligned with disclosed traction/financials"
                ),
                "stretched": _e(0, "valuation stretched vs disclosed traction"),
                "misaligned": _e(-3, "valuation misaligned with disclosed traction"),
                "unassessable": _e(-1, "alignment unassessable from disclosed data"),
            },
            "external_comparables_used": {
                "none": _e(0, "no external market data used (by rule)"),
            },
        },
        "field_labels": {
            "terms_stated": "stated terms (valuation / raise / equity)",
            "rationale_provided": "valuation rationale",
            "valuation_vs_traction": "valuation vs traction alignment",
            "external_comparables_used": "external comparables (never used)",
        },
    },
    # Direction: 10 = low material risk / well mitigated, 0 = severe unresolved risk.
    "risks": {
        "base": 5,
        "core": ["commercial_risk", "financial_risk", "execution_risk"],
        "max_unknown_core": 1,
        "fields": {
            "commercial_risk": {
                "low": _e(2, "commercial risk assessed low"),
                "moderate": _e(0, "commercial risk assessed moderate"),
                "high": _e(-3, "commercial risk assessed high"),
            },
            "financial_risk": {
                "low": _e(1, "financial risk assessed low"),
                "moderate": _e(0, "financial risk assessed moderate"),
                "high": _e(-2, "financial risk assessed high"),
            },
            "execution_risk": {
                "low": _e(1, "execution risk assessed low"),
                "moderate": _e(0, "execution risk assessed moderate"),
                "high": _e(-2, "execution risk assessed high"),
            },
            "market_risk": {
                "low": _e(1, "market risk assessed low"),
                "moderate": _e(0, "market risk assessed moderate"),
                "high": _e(-1, "market risk assessed high"),
            },
            "regulatory_risk": {
                "low": _e(1, "regulatory risk assessed low"),
                "moderate": _e(0, "regulatory risk assessed moderate"),
                "high": _e(-2, "regulatory risk assessed high"),
            },
            "concentration_risk": {
                "low": _e(1, "low concentration risk"),
                "moderate": _e(-1, "moderate concentration risk"),
                "high": _e(-2, "high concentration risk"),
            },
            "mitigations": {
                "strong": _e(1, "material mitigations in place"),
                "partial": _e(0, "partial mitigations"),
                "absent": _e(-1, "no mitigations evidenced"),
            },
        },
        "field_labels": {
            "commercial_risk": "commercial risk",
            "financial_risk": "financial risk",
            "execution_risk": "execution risk",
            "market_risk": "market risk",
            "regulatory_risk": "regulatory risk",
            "concentration_risk": "concentration risk",
            "mitigations": "risk mitigations",
        },
    },
    "investment_readiness": {
        "base": 5,
        "core": [
            "data_room_completeness",
            "financial_information_available",
            "use_of_funds_clear",
        ],
        "max_unknown_core": 1,
        "fields": {
            "data_room_completeness": {
                "complete": _e(2, "data room complete"),
                "mostly_complete": _e(1, "data room mostly complete"),
                "partial": _e(0, "data room partially complete"),
                "sparse": _e(-2, "data room sparse"),
            },
            "financial_information_available": {
                "yes": _e(1, "financial information available"),
                "partial": _e(0, "financial information partial"),
                "no": _e(-2, "financial information unavailable"),
            },
            "funding_requirement_clear": {
                "clear": _e(1, "funding requirement clear"),
                "partial": _e(0, "funding requirement partially clear"),
                "unclear": _e(-1, "funding requirement unclear"),
            },
            "use_of_funds_clear": {
                "clear": _e(1, "use of funds clear"),
                "partial": _e(0, "use of funds partially clear"),
                "unclear": _e(-1, "use of funds unclear"),
            },
            "material_dd_gaps": {
                "none": _e(1, "no material due-diligence gaps"),
                "some": _e(0, "some due-diligence gaps noted"),
                "several": _e(-2, "several material due-diligence gaps"),
            },
            # Readiness signal only - never an eligibility determination.
            "seis_eis_information": {
                "present": _e(
                    1,
                    "SEIS/EIS information present in the data room (no eligibility determination made)",
                ),
                "mentioned": _e(
                    0,
                    "SEIS/EIS mentioned but not documented (no eligibility determination made)",
                ),
                "absent": _e(-1, "SEIS/EIS information absent"),
            },
        },
        "field_labels": {
            "data_room_completeness": "data room completeness",
            "financial_information_available": "financial information availability",
            "funding_requirement_clear": "clarity of funding requirement",
            "use_of_funds_clear": "clarity of use of funds",
            "material_dd_gaps": "material due-diligence gaps",
            "seis_eis_information": "SEIS/EIS information (readiness signal only)",
        },
    },
}


def _round1(x: float) -> float:
    """Half-up rounding to 1 decimal place (deterministic, no banker's rounding)."""
    return math.floor(x * 10 + 0.5) / 10


def _round2(x: float) -> float:
    return math.floor(x * 100 + 0.5) / 100


def _clamp_score(x: float) -> int:
    return max(0, min(10, round(x)))


def validate_weights(weights: dict) -> None:
    if not weights:
        raise ScoringError("weights: empty weight set")
    for name, value in weights.items():
        if not isinstance(value, (int, float)) or value < 0:
            raise ScoringError(f"weights: invalid weight for '{name}': {value!r}")
    total = sum(weights.values())
    if total != 100:
        raise ScoringError(f"weights: must total exactly 100%, got {total}%")


def _validate_analysis(analysis) -> None:
    if not isinstance(analysis, dict):
        raise ScoringError("invalid Investment Analysis: expected a dict")
    if not analysis.get("company_name"):
        raise ScoringError("invalid Investment Analysis: company_name missing")
    sections = analysis.get("sections")
    if not isinstance(sections, dict):
        raise ScoringError("invalid Investment Analysis: sections missing")
    for category in CATEGORY_ORDER:
        section = sections.get(category)
        if not isinstance(section, dict) or not isinstance(
            section.get("signals"), dict
        ):
            raise ScoringError(
                f"invalid Investment Analysis: section '{category}' missing or malformed"
            )
        rule = RULES[category]
        signals = section["signals"]
        for field, entries in rule["fields"].items():
            value = signals.get(field)
            allowed = list(entries) + ["unknown"]
            if value not in allowed:
                raise ScoringError(
                    f"invalid Investment Analysis: {category}.{field} = {value!r}; "
                    f"allowed: {', '.join(allowed)}"
                )
        contradictions = section.get("contradictions")
        if contradictions is not None and not isinstance(contradictions, list):
            raise ScoringError(
                f"invalid Investment Analysis: {category}.contradictions must be a list"
            )


def _score_category(category: str, section: dict) -> dict:
    rule = RULES[category]
    signals = section["signals"]

    unknown_core = [f for f in rule["core"] if signals.get(f) == "unknown"]

    contradictions = section.get("contradictions") or []
    contradiction_note = (
        "Material contradiction recorded in the validated analysis: "
        + "; ".join(contradictions)
        + ". The engine does not resolve contradictions - the score below reflects "
        "the analysis as validated, with this uncertainty noted."
        if contradictions
        else None
    )

    if len(unknown_core) > rule["max_unknown_core"]:
        missing = [rule["field_labels"].get(f, f) for f in unknown_core]
        rationale = (
            "Insufficient evidence: "
            + ", ".join(missing)
            + " not established in the validated analysis. "
            "Recorded as insufficient_evidence - NOT scored zero, because absence of "
            "evidence is not evidence of weakness. This category is excluded from the "
            "weighted score and reduces coverage instead."
        )
        return {
            "score": None,
            "status": STATUS_INSUFFICIENT,
            "rationale": rationale,
            "missing_fields": missing,
            "contradiction_note": contradiction_note,
        }

    points = rule["base"]
    parts = ["base 5 (neutral baseline for sufficient evidence)"]
    for field, entries in rule["fields"].items():
        value = signals.get(field)
        if value == "unknown":
            continue  # no assumption, no points either way
        delta, label = entries[value]
        points += delta
        sign = "+" if delta > 0 else ("-" if delta < 0 else "+/-")
        parts.append(f"{sign}{abs(delta)} {label}")

    score = _clamp_score(points)
    rationale = " . ".join(parts) + f" -> {score}/10."
    if unknown_core:
        rationale += f" {len(unknown_core)} core area(s) not disclosed - no assumption made either way."
    return {
        "score": score,
        "status": STATUS_SCORED,
        "rationale": rationale,
        "missing_fields": [],
        "contradiction_note": contradiction_note,
    }


def score_investment_analysis(analysis: dict) -> dict:
    """Score a validated Investment Analysis. Pure, synchronous, deterministic."""
    validate_weights(CATEGORY_WEIGHTS)
    _validate_analysis(analysis)

    categories = []
    for category in CATEGORY_ORDER:
        outcome = _score_category(category, analysis["sections"][category])
        weight = CATEGORY_WEIGHTS[category]
        contribution = (
            None
            if outcome["score"] is None
            else _round2(outcome["score"] * weight / 10)
        )
        categories.append(
            {
                "category": category,
                "label": CATEGORY_LABELS[category],
                "score": outcome["score"],
                "weight_percent": weight,
                "weighted_contribution": contribution,
                "max_contribution": weight,
                "status": outcome["status"],
                "rationale": outcome["rationale"],
                "missing_fields": outcome["missing_fields"],
                "contradiction_note": outcome["contradiction_note"],
            }
        )

    scored = [c for c in categories if c["status"] == STATUS_SCORED]
    scored_weight = sum(c["weight_percent"] for c in scored)
    weighted_points = _round2(sum(c["weighted_contribution"] or 0 for c in scored))

    if scored_weight > 0:
        overall = _round1(weighted_points / scored_weight * 100)
        formula = f"({weighted_points:.2f} / {scored_weight}) x 100 = {overall:.1f}"
    else:
        overall = None
        formula = (
            "no category had sufficient evidence - overall score is null (not zero)"
        )

    strengths = [
        f"{c['label']} - {c['score']}/10"
        for c in sorted(scored, key=lambda c: (-c["score"], -c["weight_percent"]))
        if c["score"] >= 8
    ]
    weaknesses = [
        f"{c['label']} - {c['score']}/10"
        for c in sorted(scored, key=lambda c: (c["score"], -c["weight_percent"]))
        if c["score"] <= 4
    ]

    return {
        "scoring_version": SCORING_VERSION,
        "overall_score": overall,
        "coverage_percentage": scored_weight,
        "weighted_points": weighted_points,
        "scored_weight_percent": scored_weight,
        "categories": categories,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "insufficient_evidence": [
            c["category"] for c in categories if c["status"] == STATUS_INSUFFICIENT
        ],
        "formula": formula,
        "is_recommendation": False,
        "recommendation": None,
    }
