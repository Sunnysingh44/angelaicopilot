# Task 021 - Evidence-Grounded Prompt Construction

## Why prompt construction is a separate layer

Prompt construction sits between Evidence Assembly (Task 019) and the
Ollama interface (Task 020) so that retrieval, prompt shaping, and model
transport stay independently testable. The grounding contract lives in
exactly one place, and later tasks (investment reasoning, SEIS/EIS,
red flags) can extend the system instructions without touching
retrieval or transport.

## How it uses the Task 019 evidence package

The builder receives the EvidenceItem list exactly as Task 019 produced
it: ordered, already deduplicated upstream, and already structured. It
never re-retrieves, re-ranks, filters, rewrites, or summarises that
package - it renders each item verbatim as a numbered block.

## How the grounding instructions work

The system prompt states the evidence contract once: answer only from
the supplied evidence, treat it as authoritative, never invent or
assume facts, say when the documents do not provide sufficient
information, separate evidence from inference, and preserve
uncertainty. The user prompt repeats the contract briefly beside the
evidence, where the model reads it last. Both prompts are deliberately
short - local context windows are expensive.

## How source traceability is preserved

Each evidence block is rendered as:

    --- Evidence N ---
    Source: <filename> | Sheet: <sheet> | Chunk: <chunk id>
    <content, byte-for-byte>

Metadata is copied straight from the Task 019 item. Missing fields are
omitted, never invented, and the model is instructed to cite this
metadata when making claims.

## Why the builder never calls Ollama

Calling the model is Task 020's job. Keeping the builder a pure
function means the full unit suite runs with Ollama stopped, Qdrant
stopped, and no documents on disk, and every prompt is diffable and
replayable. An AST import-audit test pins this boundary: the module may
only import dataclasses, typing, and app.rag.evidence.

## Why investment reasoning is deliberately deferred

Task 021 ships the generic evidence contract only. Scoring, valuation,
SEIS/EIS rules, and red-flag logic are later layers that will extend
SYSTEM_INSTRUCTIONS; nothing in this module presupposes them.

## Determinism

The builder is a pure function of (question, evidence package): no
timestamps, no generated ids, no randomness. Identical inputs always
produce byte-identical prompts.

## Verification

    python -m pytest -v tests/unit/test_prompt_builder.py
    PYTHONPATH=. python -m pytest -v
    ruff check .
    black .
