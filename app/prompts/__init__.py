"""Task 021 - Evidence-grounded prompt construction layer.

Pure composition: user question + Task 019 evidence package -> prompt
for the Task 020 Ollama interface. No retrieval, no LLM calls.
"""

from app.prompts.prompt_builder import (
    PromptConstructionResult,
    construct_evidence_grounding_prompt,
)

__all__ = [
    "PromptConstructionResult",
    "construct_evidence_grounding_prompt",
]
