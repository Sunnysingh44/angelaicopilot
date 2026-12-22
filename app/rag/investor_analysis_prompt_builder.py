"""Task 022 - Angel investor analysis prompt builder (extended TASK 028).

Builds the specialist UK angel-investor analysis prompt by composing on top of
the generic evidence-grounded prompt from Task 021:

    system prompt = generic grounding prompt + investor-analysis addendum
    user prompt   = investor-analysis instructions + generic user prompt
                    (investor question, grounding rules, supplied evidence)

TASK 028: the instructions additionally request a ``scoring_signals`` block —
one qualitative signal per Task 024 scoring field, drawn from the scorer's own
rule vocabulary (imported from ``app.services.investment_scoring``, the single
source of truth). The model classifies; it never supplies a numerical score.

This module only assembles prompt text. It makes no LLM calls of any kind and
does no searching, ranking or scoring of documents. Parsing and validating
model output lives in app.rag.structured_analysis_contract.
"""

from typing import Sequence

from app.prompts.prompt_builder import (
    PromptConstructionResult,
    construct_evidence_grounding_prompt,
)
from app.rag.evidence import EvidenceItem
from app.services.investment_scoring import CATEGORY_ORDER, RULES

# Appended to the generic evidence-grounding system prompt (Task 021).
INVESTOR_ANALYSIS_SYSTEM_ADDENDUM = """\
You are acting as an analytical assistant to a UK angel investor performing
due diligence on a private-company investment opportunity. You are an
analytical assistant, not the decision-maker: the investor remains solely
responsible for any investment decision.

Analytical discipline
1. Ground every factual statement in the supplied evidence and cite the source
   (document name and chunk id) where possible. Do not invent citations.
2. Distinguish clearly between:
   - FACTS: statements taken directly from the supplied evidence;
   - INFERENCE: conclusions you draw, always labelled as inference;
   - UNCERTAINTY: where the evidence is weak, ambiguous or conflicting;
   - MISSING INFORMATION: information the data room does not contain.
3. Never invent facts, figures or history. Never fill gaps with general
   assumptions or sector averages; identify the missing information instead.
4. Do not present management claims as independently verified facts:
   attribute them to management.
5. Treat forecasts, projections, budgets and targets as forecasts - never as
   historical results. Treat the assumptions behind them as management
   assumptions unless the evidence independently supports them.
6. Highlight contradictions and material discrepancies between documents
   where detected.
7. Where a figure can be calculated from supplied evidence (for example an
   implied valuation), label it as calculated and show the inputs. Separate
   supplied figures, calculated figures and assumptions. Do not produce a
   definitive "fair valuation" unless the supplied evidence explicitly
   supports the calculation.
8. If a financial metric cannot be calculated reliably from the supplied
   evidence, mark it unavailable rather than estimating it.
9. Do not strengthen weak evidence into firm claims. State plainly when the
   evidence is insufficient, and avoid overconfidence.

SEIS/EIS
- You may identify information that appears relevant to SEIS/EIS eligibility
  (for example company age, trading status, gross assets, employee count,
  qualifying trade, prior investment history).
- Do NOT make a definitive legal or tax determination: never state that a
  company does or does not qualify for SEIS/EIS on data-room evidence alone.
- Record relevant evidence, potentially relevant information, missing
  information, and items requiring professional legal/tax confirmation.

EVIDENCE WORDING RULES (TASK 028.1):
10. Every material conclusion must be grounded in the supplied evidence.
11. When evidence is absent, write: "Not provided in the data room."
12. Never convert absence of evidence into a negative fact.
   BAD: "The company has no revenue."
   GOOD: "Historical financial statements were not provided in the analysed data room."
13. If a financial model, valuation model, or forecast workbook is present in the evidence, you MUST recognise and use it. Do not claim financials are unavailable when the evidence contains them.
14. Do not output category descriptions, headings, or questions as findings.
   Entries like "Clear articulation of the investment thesis" or "Evidence of revenue, funding rounds, or product pipeline" are placeholders, not findings. State the actual finding, or "Not provided in the data room."

SCORING SIGNALS ENUM CONSTRAINTS (TASK 028.1):
Every signal field MUST be set to exactly one of the allowed enum values.
Do NOT use synonyms, variations, or descriptive terms.
If uncertain, use 'unknown' - never invent a value.

"scalability": MUST BE ONE OF ["scalable", "partial", "unclear", "unknown"]
"""


def _build_scoring_signals_instructions() -> str:
    """Generate the scoring_signals spec from the scorer's rule tables.

    The allowed value for every field is taken verbatim from
    ``investment_scoring.RULES`` so the prompt, the contract validation and the
    scorer can never drift apart. ``"unknown"`` is always permitted and means
    "the evidence does not support a classification".
    """
    lines = []
    lines.append(
        'CRITICAL: You MUST output the "scoring_signals" field with ALL categories below.'
    )
    lines.append("This field is REQUIRED for the analysis to be valid.")
    lines.append(
        "Each signal field MUST be set to exactly one of the allowed enum values."
    )
    lines.append(
        'Only use "unknown" when there is genuinely NO evidence in the supplied documents.'
    )
    lines.append(
        'Do NOT output all fields as "unknown" - analyze the evidence carefully.\n'
    )
    for category in CATEGORY_ORDER:
        lines.append(f'    "{category}": {{')
        lines.append('      "signals": {')
        for field_name, allowed_map in RULES[category]["fields"].items():
            allowed_values = list(allowed_map) + ["unknown"]
            lines.append(
                f'        "{field_name}": "<choose one: {", ".join(allowed_values)}>",'
            )
        lines.append("      },")
        lines.append('      "contradictions": []')
        lines.append("    },")
    return "\n".join(lines)


def _build_scoring_signals_field_descriptions() -> str:
    """A compact human-readable reminder of what each category covers."""
    return (
        "team (founder experience, domain expertise, complementary skills, "
        "execution capability); market (size, growth, demand); product "
        "(problem clarity, solution strength, differentiation); traction "
        "(revenue evidence, customer base and growth); business_model (revenue "
        "model, pricing, margins); financials (actual history, profitability "
        "path, cash runway); competitive_position (competitor mapping, "
        "differentiation, barriers to entry); valuation (terms, rationale); "
        "risks (commercial, financial, execution); investment_readiness (data "
        "room completeness, financial information, funding requirement)."
    )


# Prefixed to the generic user prompt (question + grounding rules + evidence).
# The {scoring_signals_schema} placeholder is filled at import time below.
_INVESTOR_ANALYSIS_INSTRUCTIONS_TEMPLATE = """\
OUTPUT FORMAT (CRITICAL - READ FIRST):
You MUST respond with ONLY valid JSON. No other text is permitted.
- Do NOT include any text before the JSON
- Do NOT include any text after the JSON
- Do NOT use markdown code blocks (no ```json or ```)
- Do NOT include explanations, commentary, or reasoning outside the JSON
- The FIRST character of your response MUST be {{ (opening brace)
- The LAST character of your response MUST be }} (closing brace)
- The entire response must be parseable by json.loads() without modification

TASK: UK ANGEL INVESTOR ANALYSIS
Analyse the investment opportunity in the investor question below using ONLY
the evidence supplied beneath it, and return a structured JSON analysis.

Analytical categories - address each only to the extent the evidence supports
it. An empty section with a "missing" entry is a valid answer; never
fabricate one:
company_overview, investment_thesis, key_strengths, key_concerns, market,
business_model, traction, financials, valuation, team, competition (including
competitive advantage and intellectual property), risks, opportunities,
due_diligence_gaps, seis_eis, evidence_quality.

Rules for every section
- "facts": statements the evidence directly supports, with source_refs.
- "analysis": your inference, labelled as such; never presented as fact.
- "missing": information absent from the data room and what would resolve it.
- "source_refs": [{{"document": "<filename>", "chunk_id": "<chunk id>"}}]
  using only identifiers that appear in the supplied evidence.
- valuation: separate supplied figures, calculated figures and assumptions;
  do not state a definitive fair valuation unless the evidence explicitly
  supports the calculation.
- seis_eis: relevant evidence, potentially relevant items, missing
  information, items for professional confirmation - no definitive
  eligibility conclusion and no legal or tax determination.
- financials: treat forecasts as forecasts, never as historical results; if
  a metric cannot be calculated reliably, mark it unavailable.

Overall assessment
Set "overall_assessment" to exactly one of:
"compelling" | "promising" | "mixed" | "concerning" | "insufficient_evidence"
using only a value the supplied evidence justifies. This is NOT an investment
recommendation: do not output BUY / INVEST / DO NOT INVEST, and do not output
an investment score.

SCORING SIGNALS (qualitative classification ONLY) - THIS FIELD IS REQUIRED
In addition to the sections above, you MUST classify each investment criterion using
ONLY the evidence. For every field below choose exactly one of the ALLOWED ENUM VALUES shown.
Only use "unknown" when there is genuinely NO evidence in the supplied documents.
Do NOT output any numerical score - a separate deterministic engine computes
the score from these signals.
CRITICAL: You MUST use ONLY the exact enum values shown for each field. Do NOT invent synonyms or variations.
For example, if the allowed values are ["scalable", "partial", "unclear", "unknown"], you MUST use one of those exact strings.
Do NOT use "supported", "good", "bad", or any other value not in the allowed list.


Categories: {field_descriptions}

{scoring_signals_schema}

REQUIRED JSON STRUCTURE:
Return ONLY a JSON object matching this exact structure. Remember: first character must be {{, last character must be }}, no markdown fences, no commentary.
{{
  "company_overview": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "investment_thesis": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "key_strengths": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "key_concerns": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "market": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "business_model": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "traction": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "financials": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "valuation": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "team": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "competition": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "risks": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "opportunities": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "due_diligence_gaps": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "seis_eis": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "evidence_quality": {{"facts": [], "analysis": [], "missing": [], "source_refs": []}},
  "overall_assessment": "mixed",
  "scoring_signals": {{
    "team": {{"signals": {{...}}, "contradictions": []}},
    "market": {{"signals": {{...}}, "contradictions": []}},
    "product_technology": {{"signals": {{...}}, "contradictions": []}},
    "traction": {{"signals": {{...}}, "contradictions": []}},
    "business_model": {{"signals": {{...}}, "contradictions": []}},
    "financials": {{"signals": {{...}}, "contradictions": []}},
    "competitive_position": {{"signals": {{...}}, "contradictions": []}},
    "valuation": {{"signals": {{...}}, "contradictions": []}},
    "risks": {{"signals": {{...}}, "contradictions": []}},
    "investment_readiness": {{"signals": {{...}}, "contradictions": []}}
  }}
}}

CRITICAL INSTRUCTIONS FOR scoring_signals:
1. You MUST fill in ALL 10 categories with signals for every field
2. For each field, use ONLY the exact enum values shown in the schema above (after the "// MUST be one of:" comment)
3. Do NOT invent values like "supported", "good", "bad" - use ONLY the exact strings listed
4. If evidence is insufficient for a field, use "unknown"
5. The schema above shows the ALLOWED VALUES for each field - copy those exact strings

FINAL REMINDER: Your response must be valid JSON only. First character: {{. Last character: }}. No markdown. No commentary. No text outside the JSON object.
"""

INVESTOR_ANALYSIS_INSTRUCTIONS = _INVESTOR_ANALYSIS_INSTRUCTIONS_TEMPLATE.format(
    field_descriptions=_build_scoring_signals_field_descriptions(),
    scoring_signals_schema=_build_scoring_signals_instructions(),
)


def construct_investor_analysis_prompt(
    user_question: str,
    evidence_package: Sequence[EvidenceItem],
) -> PromptConstructionResult:
    """Build the UK angel-investor analysis prompt.

    Composes the Task 021 evidence-grounded prompt with the Task 022
    investor-analysis material (including the Task 028 scoring_signals
    classification request). The generic grounding instructions, the investor
    question and the assembled evidence are preserved verbatim.

    Args:
        user_question: The investor's question.
        evidence_package: Evidence items assembled upstream (Task 019).

    Returns:
        PromptConstructionResult ready for the Task 020 LLM interface.

    Raises:
        ValueError: If user_question is empty or evidence_package is None.
    """
    if not isinstance(user_question, str) or not user_question.strip():
        raise ValueError("user_question must be a non-empty string")
    if evidence_package is None:
        raise ValueError("evidence_package must not be None")

    base = construct_evidence_grounding_prompt(user_question, evidence_package)

    return PromptConstructionResult(
        system_prompt=base.system_prompt.rstrip()
        + "\n\n"
        + INVESTOR_ANALYSIS_SYSTEM_ADDENDUM,
        user_prompt=INVESTOR_ANALYSIS_INSTRUCTIONS + "\n\n" + base.user_prompt,
    )
