# Task 022 - Angel Investor Analysis Layer
## Purpose
Defines how the local LLM analyses a UK angel-investment opportunity and what
structured result the application can rely on. The layer constructs prompts
and validates results; it never calls the LLM and never performs document
searches of any kind.
## Architecture
    RAG (unchanged)
      -> Evidence Assembly (unchanged)
      -> Generic Prompt Builder, Task 021 (unchanged)
      -> Angel Investor Analysis Prompt, Task 022   <-- this task
      -> Local LLM Interface, Task 020 (unchanged)
      -> Qwen
      -> Structured Analysis Result, Task 022       <-- this task
The investor prompt is a strict composition of the Task 021 prompt:
    system = generic grounding prompt + investor-analysis addendum
    user   = investor-analysis instructions + generic user prompt
so the generic grounding rules, the investor question and the evidence are
preserved verbatim. This is why the layer does not call the LLM interface
directly: Task 020 remains the single integration point, and prompt
construction stays deterministic and unit-testable.
## Analytical categories
company_overview, investment_thesis, key_strengths, key_concerns, market,
business_model, traction, financials, valuation, team, competition, risks,
opportunities, due_diligence_gaps, seis_eis, evidence_quality.
Every section carries facts (evidence-supported), analysis (labelled
inference), missing (absent information) and source_refs.
## Evidence grounding
Facts must be traceable to supplied evidence via source_refs entries of the
form document + chunk_id (the existing identifiers). Inference is always
labelled. Management claims are attributed, never presented as independently
verified. Citations are never invented.
## Missing information
Empty sections are valid and mean insufficient evidence. Canonical wording is
available as structured_analysis_contract.INSUFFICIENT_EVIDENCE, and
due_diligence_gaps records what would resolve each gap. Validation never
penalises honest uncertainty.
## Forecasts
The prompt requires forecasts, projections and budgets to be treated as
forecasts - never as historical results - and their assumptions to be treated
as management assumptions unless independently supported.
## SEIS/EIS
The prompt may surface evidence relevant to eligibility (company age, trading
status, gross assets, employee count, qualifying trade, prior investments)
but must not make a definitive legal or tax determination. It records
relevant evidence, potentially relevant items, missing information and items
needing professional confirmation.
## Valuation
Stated valuation, funding sought, equity offered and any implied valuation
may be identified. Supplied figures, calculated figures and assumptions are
kept separate, and no definitive fair valuation is produced unless the
evidence explicitly supports the calculation.
## Structured output contract
parse_investor_analysis(raw_output, question) returns an
InvestorAnalysisResult or raises InvalidAnalysisOutputError. Invalid output
is rejected, never silently repaired, invented or discarded. Retry and
repair behaviour is deliberately left to a later task.
overall_assessment is one of: compelling, promising, mixed, concerning,
insufficient_evidence. It is not an investment recommendation and not a
score.
## Verification
    python -m pytest -v tests/unit/rag/test_investor_analysis.py
    PYTHONPATH=. python -m pytest -v
    ruff check .
    black .
