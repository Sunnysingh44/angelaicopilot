#!/usr/bin/env python3
"""TASK 028.1 — inspect the exact canonical object handed to the scorer.

Temporary diagnostic (NOT imported by production). It wraps
``score_investment_analysis`` to capture its input, runs the real pipeline
against a data room, and prints:

* the evidence-count chain: retrieved -> passed to the LLM -> represented in
  the canonical analysis (via source_refs);
* for every scoring category: how many signals are populated vs "unknown";
* for every canonical section: populated vs empty, and evidence count.

Run from the repository root::

    export OLLAMA_MODEL=qwen3-coder:30b
    export OLLAMA_TIMEOUT=600
    PYTHONPATH=. python task028_1/inspect_scoring_inputs.py data/test_data_room/Bug_Biome
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the repo root is importable regardless of CWD.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scripts.analyse_data_room as runner  # noqa: E402
from app.services.investment_scoring import (  # noqa: E402
    CATEGORY_ORDER,
    RULES,
    score_investment_analysis,
)

captured: dict = {}


def _capturing_score(analysis: dict) -> dict:
    """Wrap the real scorer, recording its exact input first."""
    captured["input"] = analysis
    return score_investment_analysis(analysis)


def _print_canonical(result: object) -> None:
    """Print populated/empty status + evidence count per canonical section."""
    print("\nCanonical InvestmentAnalysis sections:")
    sections = getattr(result, "sections", {}) or {}
    for name, section in sections.items():
        facts = len(getattr(section, "facts", []) or [])
        analysis = len(getattr(section, "analysis", []) or [])
        missing = len(getattr(section, "missing", []) or [])
        refs = len(getattr(section, "source_refs", []) or [])
        populated = bool(facts or analysis or refs)
        status = "populated" if populated else "EMPTY"
        print(
            "  %-20s %-10s facts=%-2d analysis=%-2d missing=%-2d evidence_refs=%d"
            % (name, status, facts, analysis, missing, refs)
        )

    scoring_signals = getattr(result, "scoring_signals", {}) or {}
    print("\nScoring signals (populated vs 'unknown'):")
    for category in CATEGORY_ORDER:
        ss = scoring_signals.get(category)
        signals = getattr(ss, "signals", {}) if ss else {}
        rule = RULES[category]
        non_unknown = sum(1 for v in signals.values() if v != "unknown")
        unknown_core = sum(1 for f in rule["core"] if signals.get(f) == "unknown")
        verdict = (
            "WOULD SCORE"
            if non_unknown and unknown_core <= rule["max_unknown_core"]
            else "insufficient"
        )
        print(
            "  %-24s signals=%-2d/%-2d core_unknown=%d/%d -> %s"
            % (
                category,
                non_unknown,
                len(signals),
                unknown_core,
                len(rule["core"]),
                verdict,
            )
        )


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: inspect_scoring_inputs.py <data-room-directory>")
        sys.exit(2)

    # Wrap the scorer so we capture exactly what the runner sends it.
    runner.score_investment_analysis = _capturing_score

    # Wrap the investor-analysis adapter to report the evidence passed in.
    original_analyse = runner.InvestorAnalysisAdapter.analyze

    def _counting_analyse(self, context, request):
        print("\nEvidence passed to the LLM: %d unique chunks" % len(list(context)))
        return original_analyse(self, context, request)

    runner.InvestorAnalysisAdapter.analyze = _counting_analyse

    # Capture the canonical result the scorer bridge receives.
    original_bridge = runner.canonical_to_scorer_input

    def _capturing_bridge(result, company):
        captured["result"] = result
        return original_bridge(result, company)

    runner.canonical_to_scorer_input = _capturing_bridge

    exit_code = runner.main(["inspect", sys.argv[1]])

    if "result" in captured:
        _print_canonical(captured["result"])
    if "input" in captured:
        print("\nScorer received company_name:", captured["input"].get("company_name"))
        signals = captured["input"].get("signals", {})
        total_signals = sum(len(v) for v in signals.values() if isinstance(v, dict))
        unknown_signals = sum(
            1
            for v in signals.values()
            if isinstance(v, dict)
            for field_val in v.values()
            if field_val == "unknown"
        )
        print(
            f"Scorer received {total_signals} signals, {unknown_signals} marked 'unknown'"
        )
    print("\nRunner exit code:", exit_code)
    print(
        "\nIf every category reads signals=0 -> the model is still not emitting"
        "\nscoring_signals (check _SCHEMA_REMINDER was patched). If signals are"
        "\npopulated but core_unknown is high -> the evidence genuinely lacks"
        "\nthose criteria (a legitimate n/a)."
    )


if __name__ == "__main__":
    main()
