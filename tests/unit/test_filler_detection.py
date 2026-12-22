"""Unit tests for generic filler detection (TASK 028.1).

Deterministic, stdlib-only. No Ollama, Qdrant, network or filesystem.
"""

from __future__ import annotations

from app.rag.filler_detection import is_generic_filler, remove_generic_filler

# Placeholder statements that are NOT findings (from the task's BAD list).
FILLER = (
    "Clear articulation of the investment thesis or expected returns.",
    "Evidence of revenue, funding rounds, or product pipeline.",
    "Specific strategic opportunities or expansion plans.",
    "Detailed information about the management team.",
)

# Genuine evidence-grounded findings that must NEVER be flagged.
GENUINE = (
    "BugBiome has secured support from industry players like Bayer and Croda.",
    "The financial model projects licensing royalties from four assets.",
    "United Oilseeds signed a two-year data generation project.",
    "Founder equity is illustrative and assumes no secondary issuance.",
)


def test_placeholder_findings_are_detected():
    for text in FILLER:
        assert is_generic_filler(text, has_source_refs=False), text


def test_genuine_findings_are_not_flagged():
    for text in GENUINE:
        assert not is_generic_filler(text, has_source_refs=False), text


def test_sourced_statements_are_never_filler():
    """Even pattern-matching text is kept when it carries source_refs."""
    for text in FILLER:
        assert not is_generic_filler(text, has_source_refs=True), text


def test_filler_is_relocated_to_missing_not_discarded():
    section = {
        "facts": ["BugBiome has secured support from Bayer."],
        "analysis": ["Evidence of revenue, funding rounds, or product pipeline."],
        "missing": [],
        "source_refs": [],
    }
    moved = remove_generic_filler(section)
    assert moved is True
    # The genuine fact stays in facts.
    assert section["facts"] == ["BugBiome has secured support from Bayer."]
    # The filler left analysis and landed in missing (information preserved).
    assert section["analysis"] == []
    assert (
        "Evidence of revenue, funding rounds, or product pipeline."
        in section["missing"]
    )


def test_filler_is_deduplicated_in_missing():
    filler = "Specific strategic opportunities or expansion plans."
    section = {
        "facts": [filler],
        "analysis": [filler],
        "missing": [],
        "source_refs": [],
    }
    remove_generic_filler(section)
    assert section["missing"].count(filler) == 1


def test_no_filler_means_no_change():
    section = {
        "facts": ["The model includes an AMPS scenario add-on."],
        "analysis": [],
        "missing": [],
        "source_refs": [{"document": "model.xlsx", "chunk_id": "c1"}],
    }
    snapshot = {k: list(v) for k, v in section.items()}
    assert remove_generic_filler(section) is False
    assert section["facts"] == snapshot["facts"]


def test_non_string_entries_are_left_alone():
    section = {"facts": [None, 42], "analysis": [], "missing": [], "source_refs": []}
    assert remove_generic_filler(section) is False
    assert section["facts"] == [None, 42]
