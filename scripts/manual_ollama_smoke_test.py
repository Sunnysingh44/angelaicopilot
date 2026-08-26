#!/usr/bin/env python3
"""
Manual Ollama Smoke Test Script

This script performs a manual smoke test with a real Ollama instance.
It is NOT part of the regular test suite and should be run manually
when verifying the Investment Analysis Engine with a live Ollama service.

Ruff note: the project imports carry `# noqa: E402` because they must run
AFTER the sys.path bootstrap below. That ordering is intentional and
standard for standalone scripts in scripts/.
"""

import os
import sys
from pathlib import Path

# Add the project root to the path so imports work
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# ADAPT: confirm your concrete LLM service class name with:
#   grep -n "^class \|^def " app/llm/service.py
from app.core.investment_analysis_engine import (  # noqa: E402
    InvestmentAnalysisEngine,
)
from app.llm.service import LLMService  # noqa: E402
from app.rag.evidence import assemble_evidence  # noqa: E402
from app.rag.investor_analysis_prompt_builder import (  # noqa: E402
    construct_investor_analysis_prompt,
)
from app.rag.structured_analysis_contract import (  # noqa: E402
    analysis_to_dict,
)


def main():
    """Run the manual Ollama smoke test"""
    print("Starting manual Ollama smoke test for Investment Analysis Engine...")

    # Check if Ollama is available
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    print(f"Testing with Ollama at: {ollama_url}")

    try:
        # Create the components.
        # ADAPT: use your configured production Qwen model name here.
        llm_service = LLMService(model_name=os.getenv("OLLAMA_MODEL", "qwen:7b"))
        # The Task 022 builder is a plain function — inject it directly.
        prompt_builder = construct_investor_analysis_prompt
        engine = InvestmentAnalysisEngine(
            llm_service=llm_service,
            prompt_builder=prompt_builder,
        )

        # Assemble small deterministic evidence with the REAL Task 019
        # assembler, then pass the item sequence the builder expects.
        retrieval_results = [
            {
                "chunk_text": "Example Ltd reported revenue of £500,000 in FY2025.",
                "chunk_id": "chunk-001",
                "filename": "example_ltd_fy2025.pdf",
                "company": "Example Ltd",
            },
            {
                "chunk_text": "Management forecasts revenue of £1.2m in FY2026.",
                "chunk_id": "chunk-002",
                "filename": "example_ltd_fy2025.pdf",
                "company": "Example Ltd",
            },
        ]
        evidence_package = assemble_evidence(retrieval_results)

        question = "What is your assessment of this investment opportunity?"

        print("\nRunning investment analysis...")
        print(f"Question: {question}")
        print(f"Evidence items: {len(evidence_package.items)}")

        # Run the analysis
        result = engine.analyse(question, evidence_package.items)

        print("\n✅ Investment Analysis completed successfully!")
        print(f"Question: {result.question}")
        print(f"Overall Assessment: {result.overall_assessment.value}")
        print(f"Sections: {len(result.sections)}")

        print("\nFull Result:")
        print(analysis_to_dict(result))

    except Exception as e:
        print(f"\n❌ Error during smoke test: {str(e)}")
        import traceback

        traceback.print_exc()
        return False

    print("\n🎉 Manual Ollama smoke test completed successfully!")
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
