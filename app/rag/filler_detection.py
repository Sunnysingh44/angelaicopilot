# File: app/rag/filler_detection.py
"""Generic filler detection for canonical analysis findings (TASK 028.1).

Detects template-like placeholder "findings" - statements that describe a
category or an absence rather than reporting an evidence-grounded fact - and
neutralises them so they never masquerade as findings.

Detection is deliberately generic (no company-specific phrases). A finding is
considered filler when it reads as a description of what should exist or what
is missing (a noun-phrase checklist item) rather than a statement of what the
evidence shows, AND it carries no source references.

Filler is never silently dropped: it is relocated to the section's ``missing``
list, preserving the information honestly ("this was not evidenced") instead
of presenting a placeholder as a fact.
"""

from __future__ import annotations

import re
from typing import List

# Template patterns that indicate a placeholder / checklist item rather than a
# finding. Generic on purpose; each matches a noun-phrase description.
_FILLER_PATTERNS = (
    # "Clear articulation of ...", "Specific strategic ...", "Detailed ..."
    re.compile(
        r"^(clear|specific|detailed|comprehensive|strong|robust|lack of|absence of)\b",
        re.IGNORECASE,
    ),
    # "Evidence of ...", "Information about ...", "Details of ..."
    re.compile(
        r"\b(evidence of|information (?:about|on|regarding)|details? of|"
        r"description of|overview of|articulation of)\b",
        re.IGNORECASE,
    ),
)


def is_generic_filler(text: str, has_source_refs: bool) -> bool:
    """Return True when ``text`` is a generic placeholder, not a finding.

    A statement is only treated as filler when it matches a template pattern
    AND carries no source references. Genuinely evidence-grounded statements
    (with source_refs) are never flagged, even if they happen to match a
    pattern, so real findings are never lost.

    Args:
        text: The candidate finding text.
        has_source_refs: Whether the enclosing section has source references.

    Returns:
        True when the text should be treated as filler.
    """
    if has_source_refs:
        return False
    cleaned = text.strip()
    if not cleaned or len(cleaned) < 12:
        return False
    return any(pattern.search(cleaned) for pattern in _FILLER_PATTERNS)


def remove_generic_filler(section: dict) -> bool:
    """Relocate filler findings from facts/analysis into ``missing``.

    Mutates ``section`` in place. Fillers are appended to ``missing``
    (de-duplicated) so the information is preserved as "not sufficiently
    evidenced" rather than discarded.

    Args:
        section: A canonical section dict with facts/analysis/missing lists.

    Returns:
        True when at least one finding was relocated.
    """
    if not isinstance(section.get("facts"), list) or not isinstance(
        section.get("analysis"), list
    ):
        return False
    missing = section.setdefault("missing", [])
    if not isinstance(missing, list):
        return False
    has_refs = bool(section.get("source_refs"))
    moved = False
    for key in ("facts", "analysis"):
        items = section.get(key) or []
        kept: List[str] = []
        for item in items:
            if isinstance(item, str) and is_generic_filler(item, has_refs):
                if item.strip() not in missing:
                    missing.append(item.strip())
                moved = True
            else:
                kept.append(item)
        section[key] = kept
    return moved
