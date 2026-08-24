"""Task 022 - Angel investor analysis prompt builder.

Builds the specialist UK angel-investor analysis prompt by composing on top of
the generic evidence-grounded prompt from Task 021:

    system prompt = generic grounding prompt + investor-analysis addendum
    user prompt   = investor-analysis instructions + generic user prompt
                    (investor question, grounding rules, supplied evidence)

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
"""

# Prefixed to the generic user prompt (question + grounding rules + evidence).
INVESTOR_ANALYSIS_INSTRUCTIONS = """\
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
- "source_refs": [{"document": "<filename>", "chunk_id": "<chunk id>"}]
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

Return ONLY a JSON object of this shape (no markdown fences, no commentary):
{
  "company_overview": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "investment_thesis": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "key_strengths": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "key_concerns": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "market": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "business_model": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "traction": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "financials": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "valuation": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "team": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "competition": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "risks": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "opportunities": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "due_diligence_gaps": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "seis_eis": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "evidence_quality": {"facts": [], "analysis": [], "missing": [], "source_refs": []},
  "overall_assessment": "mixed"
}
"""


def construct_investor_analysis_prompt(
    user_question: str,
    evidence_package: Sequence[EvidenceItem],
) -> PromptConstructionResult:
    """Build the UK angel-investor analysis prompt.

    Composes the Task 021 evidence-grounded prompt with the Task 022
    investor-analysis material. The generic grounding instructions, the
    investor question and the assembled evidence are preserved verbatim.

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
        user_prompt=INVESTOR_ANALYSIS_INSTRUCTIONS + "\n" + base.user_prompt,
    )
