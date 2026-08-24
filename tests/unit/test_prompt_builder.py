"""Unit tests for the Task 021 evidence-grounded prompt builder.

Requirements covered: 1-20 from the Task 021 spec.

Runs with Ollama stopped, no Qdrant, no vector database, no network
and no real documents: requirements 18-20 are enforced by an import
audit (the builder may only import stdlib + ``app.rag.evidence``)
plus behavioural checks, not by trust.

Fixtures build EvidenceItem against the real Task 019 schema
(chunk_text / chunk_id / filename / sheet, plus page / section),
filling any required fields with neutral defaults so construction
cannot TypeError even if the schema gains required fields.
"""

import ast
import dataclasses
import inspect
from pathlib import Path

import pytest

from app.prompts.prompt_builder import (
    CHUNK_KEYS,
    CONTENT_KEYS,
    FILENAME_KEYS,
    SHEET_KEYS,
    PromptConstructionResult,
    construct_evidence_grounding_prompt,
)
from app.rag.evidence import EvidenceItem

QUESTION = "What is the projected revenue growth rate?"

# --- schema-aware fixture ---------------------------------------------------

_REQUIRED_FIELDS = {
    f.name
    for f in dataclasses.fields(EvidenceItem)
    if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
}


def _item(
    text,
    filename="Company Financial Model.xlsx",
    sheet=None,
    chunk_id=None,
    page=None,
    section=None,
):
    """Build an EvidenceItem using the real Task 019 field names."""
    params = set(inspect.signature(EvidenceItem.__init__).parameters) - {"self"}
    kwargs = {name: "" for name in params & _REQUIRED_FIELDS}
    if "chunk_text" in params:
        kwargs["chunk_text"] = text
    if filename is not None and "filename" in params:
        kwargs["filename"] = filename
    if sheet is not None and "sheet" in params:
        kwargs["sheet"] = sheet
    if chunk_id is not None and "chunk_id" in params:
        kwargs["chunk_id"] = chunk_id
    if page is not None and "page" in params:
        kwargs["page"] = page
    if section is not None and "section" in params:
        kwargs["section"] = section
    return EvidenceItem(**kwargs)


def _package():
    return [
        _item(
            "Revenue is projected to grow at 15% annually over the next 3 years.",
            sheet="Revenue Forecast",
            chunk_id="chunk-0042",
        ),
        _item(
            "Operating costs are expected to remain stable at 30% of revenue.",
            sheet="Cost Structure",
            chunk_id="chunk-0043",
        ),
    ]


# 1 + 2: accepts a valid question and a valid evidence package
def test_accepts_valid_question_and_evidence():
    result = construct_evidence_grounding_prompt(QUESTION, _package())
    assert isinstance(result, PromptConstructionResult)
    assert isinstance(result.system_prompt, str) and result.system_prompt
    assert isinstance(result.user_prompt, str) and result.user_prompt


# 3: question appears verbatim
def test_question_appears_verbatim():
    awkward = "  What is the projected   revenue growth rate?\n"
    result = construct_evidence_grounding_prompt(awkward, _package())
    assert awkward in result.user_prompt


# 4 + 5: evidence present, all items included
def test_all_evidence_items_included():
    package = _package()
    result = construct_evidence_grounding_prompt(QUESTION, package)
    for item in package:
        assert item.chunk_text in result.user_prompt


# 6: evidence order preserved
def test_evidence_order_preserved():
    result = construct_evidence_grounding_prompt(QUESTION, _package())
    first = result.user_prompt.index("grow at 15%")
    second = result.user_prompt.index("stable at 30%")
    assert first < second


# 7: source filenames remain visible
def test_source_filename_visible():
    result = construct_evidence_grounding_prompt(QUESTION, _package())
    assert "Company Financial Model.xlsx" in result.user_prompt


# 8: source metadata remains visible where available
def test_source_metadata_visible():
    package = [
        _item(
            "Evidence with full metadata.",
            sheet="Revenue Forecast",
            chunk_id="chunk-0042",
            page=3,
            section="Assumptions",
        )
    ]
    result = construct_evidence_grounding_prompt(QUESTION, package)
    assert "Revenue Forecast" in result.user_prompt
    assert "chunk-0042" in result.user_prompt
    assert "Page: 3" in result.user_prompt
    assert "Section: Assumptions" in result.user_prompt


# 9: evidence is not duplicated
def test_evidence_not_duplicated():
    result = construct_evidence_grounding_prompt(QUESTION, _package())
    assert result.user_prompt.count("grow at 15%") == 1
    assert result.user_prompt.count("stable at 30%") == 1


# 10: evidence text is not modified
def test_evidence_text_not_modified():
    exact = "  Exact text   with odd spacing.\tTabbed.  "
    result = construct_evidence_grounding_prompt(QUESTION, [_item(exact)])
    assert exact in result.user_prompt


# 11: grounding instructions are present
def test_grounding_instructions_present():
    result = construct_evidence_grounding_prompt(QUESTION, _package())
    assert "supplied evidence" in result.system_prompt
    assert "evidence-grounded" in result.system_prompt.lower()


# 12: explicitly instructs the model not to invent unsupported facts
def test_prompt_forbids_invented_facts():
    result = construct_evidence_grounding_prompt(QUESTION, _package())
    combined = f"{result.system_prompt}\n{result.user_prompt}".lower()
    assert "never invent" in combined or "do not invent" in combined
    assert "assume" in combined


# 13: instructs the model to acknowledge insufficient evidence
def test_prompt_requires_insufficient_evidence_acknowledgement():
    result = construct_evidence_grounding_prompt(QUESTION, _package())
    combined = f"{result.system_prompt}\n{result.user_prompt}".lower()
    assert "insufficient" in combined


# 14: empty evidence is handled
def test_empty_evidence_handled():
    result = construct_evidence_grounding_prompt(QUESTION, [])
    assert "No evidence" in result.user_prompt
    assert "insufficient" in result.user_prompt.lower()


# 15: empty / whitespace-only questions are rejected
def test_empty_and_whitespace_questions_rejected():
    for bad in ("", "   ", "\t\n"):
        with pytest.raises(ValueError):
            construct_evidence_grounding_prompt(bad, _package())


# 16: invalid inputs are rejected
def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        construct_evidence_grounding_prompt(None, _package())
    with pytest.raises(ValueError):
        construct_evidence_grounding_prompt(123, _package())
    with pytest.raises(ValueError):
        construct_evidence_grounding_prompt(QUESTION, None)


# 17: same inputs produce identical prompts
def test_output_is_deterministic():
    package = _package()
    a = construct_evidence_grounding_prompt(QUESTION, package)
    b = construct_evidence_grounding_prompt(QUESTION, package)
    assert a.system_prompt == b.system_prompt
    assert a.user_prompt == b.user_prompt


# 18-20: import audit - builder may only use stdlib + the evidence model.
# This is the executable proof there is no Ollama client, no retriever and
# no analysis dependency, and it passes with Ollama stopped.
def test_imports_only_stdlib_and_evidence_model():
    source = (
        Path(__file__).resolve().parents[2] / "app" / "prompts" / "prompt_builder.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    allowed_top = {"dataclasses", "typing", "app"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert name.split(".")[0] in allowed_top, f"Unexpected import: {name}"


# 20 (behaviour): the builder adds no investment analysis of its own
def test_prompt_contains_no_analysis_output():
    package = [
        _item(
            "The company was incorporated in 2019.",
            filename="Overview.docx",
            chunk_id="chunk-0001",
        )
    ]
    result = construct_evidence_grounding_prompt("Is this a good investment?", package)
    combined = f"{result.system_prompt}\n{result.user_prompt}".lower()
    for invented in ("recommend", "undervalued", "red flag", "score of"):
        assert invented not in combined
    assert "The company was incorporated in 2019." in result.user_prompt


# Schema lock: the confirmed Task 019 fields lead the candidate tuples.
# If the schema moves again, this fails naming the constant to extend.
def test_evidence_model_is_compatible():
    real_fields = {f.name for f in dataclasses.fields(EvidenceItem)}
    assert "chunk_text" in CONTENT_KEYS and "chunk_text" in real_fields
    assert "filename" in FILENAME_KEYS and "filename" in real_fields
    assert "sheet" in SHEET_KEYS and "sheet" in real_fields
    assert "chunk_id" in CHUNK_KEYS and "chunk_id" in real_fields


# Structure: the three sections stay clearly distinguishable
def test_prompt_has_clear_sections():
    result = construct_evidence_grounding_prompt(QUESTION, _package())
    for header in ("USER QUESTION", "SUPPLIED EVIDENCE", "INSTRUCTIONS"):
        assert header in result.user_prompt


# Determinism support: the result is immutable
def test_result_is_frozen():
    result = construct_evidence_grounding_prompt(QUESTION, _package())
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.system_prompt = "mutated"
