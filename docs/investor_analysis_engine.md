# Investment Analysis Engine (Task 023)

Concise documentation for the orchestration layer added in Task 023.
Import root: `app` (matches the existing test suite).

## Role

`app/services/investment_analysis_engine.py` is a thin orchestration
layer. It turns pre-assembled investor-analysis evidence into a validated
`InvestmentAnalysis` by delegating to components that already exist:

    evidence (already retrieved upstream)
        -> InvestorAnalysisPromptBuilder   (Task 022, reused unchanged)
        -> final prompt
        -> existing LLMService             (reused unchanged)
        -> InvestmentAnalysis.from_json + validate()
        -> InvestmentAnalysis              (Task 022 model)

Public interface:

    analyse(question: str, evidence: Dict[str, Any]) -> InvestmentAnalysis

## Inputs

- `question`: the investor question to analyse.
- `evidence`: the assembled evidence context produced by the upstream
  evidence-assembly step. The engine never retrieves evidence itself.

## Outputs

- A validated `InvestmentAnalysis` instance — exactly what the Task 022
  model validates, nothing added. No scores, no rankings, no INVEST /
  DO NOT INVEST recommendation.
- On failure: a typed exception (see Error handling). The engine never
  returns a placeholder "analysis unavailable" object.

## Relationship with RAG

None at call time. Retrieval, chunking, embeddings and Qdrant access all
happen upstream. The engine receives evidence; it does not look for it.
This keeps the engine trivially testable with a mocked LLM boundary and
prevents a second retrieval path from drifting out of sync with the first.

## Relationship with the prompt builder

The engine holds one `InvestorAnalysisPromptBuilder` (the Task 022
builder, imported from `app.rag.investor_analysis_prompt_builder`)
and calls `build(question=..., evidence=...)`. It contains zero
duplicated investor-analysis instructions and never assembles a second
version of the prompt.

## Relationship with Ollama

The engine holds the existing `LLMService`
(`app.llm.service`) and calls `generate(prompt)`. It creates no
second client, owns no HTTP configuration, and hard-codes no model name,
URL, timeout, temperature or token limit — those remain owned by the
existing service configuration, which keeps analysis deterministic per
the project's existing settings.

## Structured output validation

1. Receive the raw string the service returns.
2. Empty/whitespace response -> `InvestmentAnalysisError`.
3. `InvestmentAnalysis.from_json(response)` — malformed JSON, missing
   required fields, wrong types, out-of-range enums ->
   `InvalidStructuredOutputError`.
4. `analysis.validate()` — model-level validation must pass.
5. Return the validated model.

Nothing is silently accepted, silently repaired, or silently invented.
There is no automatic retry in Task 023.

## Error handling

| Situation                        | Result                                    |
| -------------------------------- | ----------------------------------------- |
| Prompt build failure             | `PromptBuildingError` (propagated)        |
| LLM service failure              | `LLMServiceError` (propagated unchanged)  |
| Empty LLM response               | `InvestmentAnalysisError`                 |
| Malformed / invalid structure    | `InvalidStructuredOutputError`            |
| Anything else unexpected         | `InvestmentAnalysisError` (wrapped)       |

An operational failure (exception) and a legitimate analytical conclusion
of insufficient evidence (a valid `InvestmentAnalysis`) are distinct
cases and remain distinct in code.

## Logging

Logged: analysis started / completed / failed and exception reasons.
Never logged: prompts, LLM responses, evidence text, or any company
content — the data room is commercially sensitive. Two unit tests
(`test_engine_does_not_log_full_prompt`,
`test_engine_does_not_log_full_llm_response`) pin this behaviour down.

## Why the engine does not perform retrieval

Retrieval already exists upstream with its own tests. Re-implementing it
here would create a second source of truth for search behaviour, couple
the engine to Qdrant, and make unit testing require infrastructure. The
engine's contract is: evidence in, validated analysis out.

## Why the engine does not make recommendations

Scoring, ranking and final INVEST / DO NOT INVEST decisions are later
tasks with their own evidence requirements and auditability needs. The
engine returns the model's structured analysis untouched so downstream
