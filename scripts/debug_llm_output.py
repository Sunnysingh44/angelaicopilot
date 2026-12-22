#!/usr/bin/env python3
"""Debug script to see what the LLM is actually outputting."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.investment_analysis_engine import InvestmentAnalysisEngine
from app.llm.service import LocalLLMService
from app.rag.evidence import EvidenceItem
from app.rag.investor_analysis_prompt_builder import construct_investor_analysis_prompt

# Create a simple test question and evidence
question = "Assess this company as an investment opportunity."

# Create minimal evidence items
evidence_items = [
    EvidenceItem(
        id="1",
        claim="Company has strong IP portfolio",
        source_document="test.pdf",
        source_location="page 1",
        content="The company has four licensing assets and three partnership flagships.",
    ),
    EvidenceItem(
        id="2",
        claim="Financial model exists",
        source_document="financial_model.xlsx",
        source_location="sheet 1",
        content="Structured financial model with rNPV calculations.",
    ),
]

# Build the prompt
prompt_result = construct_investor_analysis_prompt(question, evidence_items)

print("=" * 80)
print("PROMPT SENT TO LLM:")
print("=" * 80)
print(f"System prompt length: {len(prompt_result.system_prompt)} chars")
print(f"User prompt length: {len(prompt_result.user_prompt)} chars")
print("\nUser prompt (last 2000 chars):")
print(prompt_result.user_prompt[-2000:])
print("\n" + "=" * 80)

# Create LLM service and engine
llm_service = LocalLLMService()
engine = InvestmentAnalysisEngine(llm_service)

print("\nCalling LLM...")
print("=" * 80)

try:
    result = engine.analyze(question, evidence_items)

    print("\nLLM OUTPUT:")
    print("=" * 80)
    print(f"Overall assessment: {result.overall_assessment}")
    print("\nSections:")
    for section_name, section in result.sections.items():
        print(
            f"  {section_name}: {len(section.facts)} facts, {len(section.analysis)} analysis"
        )

    print(f"\nScoring signals: {result.scoring_signals}")

    if result.scoring_signals:
        print("\nScoring signals breakdown:")
        for category, signals in result.scoring_signals.items():
            print(f"  {category}:")
            for field, value in signals.items():
                print(f"    {field}: {value}")
    else:
        print("\n*** WARNING: scoring_signals is None or empty! ***")

    print("\n" + "=" * 80)
    print("RAW LLM RESPONSE (first 3000 chars):")
    print("=" * 80)
    # We can't easily get the raw response, but we can see the parsed result

except Exception as e:
    print(f"\nERROR: {e}")
    import traceback

    traceback.print_exc()
