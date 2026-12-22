"""
Investment Analysis Engine (Task 023) — orchestration layer.

Flow:
    evidence (assembled upstream)
        -> construct_investor_analysis_prompt  (Task 022, reused)
        -> existing LLM/Ollama service         (reused; single generate() call)
        -> strict parse + validate (Task 022 contract)
        -> InvestorAnalysisResult              (Task 022 contract)

The prompt builder is injected as a plain callable — in production that is
`app.rag.investor_analysis_prompt_builder.construct_investor_analysis_prompt`,
invoked as `prompt_builder(question, evidence)`. The builder expects a
Sequence[EvidenceItem] (upstream callers pass `evidence_package.items`)
and returns a PromptConstructionResult, which the engine forwards to the
existing LLM service unchanged.

The engine deliberately does NOT retrieve evidence, touch Qdrant or
SQLite, parse documents, compute embeddings, score investments, or
issue INVEST / DO NOT INVEST recommendations. Those live elsewhere.

Logging policy: lifecycle events, sizes and exception types only.
Prompts, LLM responses and evidence content are commercially
sensitive and are never logged.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, Callable, Optional

from app.core.exceptions import (
    InvalidStructuredOutputError,
    InvestmentAnalysisError,
    LLMServiceError,
    PromptBuildingError,
)
from app.rag.structured_analysis_contract import (
    InvalidAnalysisOutputError,
    InvestorAnalysisResult,
    parse_investor_analysis,
)

if TYPE_CHECKING:
    # Type-only: at runtime the engine depends on the service's
    # generate(prompt) contract, not on a concrete class name.
    from app.llm.service import LLMService

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class InvestmentAnalysisEngine:
    """Orchestrates one evidence-grounded investment analysis."""

    def __init__(
        self,
        llm_service: LLMService,
        prompt_builder: Callable[[str, Any], Any],
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if llm_service is None:
            raise ValueError("llm_service is required")
        if prompt_builder is None:
            raise ValueError("prompt_builder is required")
        self.llm_service = llm_service
        self.prompt_builder = prompt_builder
        self.logger = logger or logging.getLogger(__name__)

    def analyse(self, question: str, evidence: Any) -> InvestorAnalysisResult:
        """Run one analysis. Returns a validated InvestorAnalysisResult.

        Raises:
            PromptBuildingError: the prompt could not be built.
            LLMServiceError: the LLM/Ollama service failed (propagated).
            InvalidStructuredOutputError: response unparseable or invalid.
            InvestmentAnalysisError: empty response / unexpected failure.
        """
        self.logger.info(
            "investment analysis started | evidence items: %d",
            self._evidence_count(evidence),
        )

        prompt_result = self._build_prompt(question, evidence)
        raw = self._call_llm(prompt_result)
        result = self._parse_and_validate(raw, question)

        self.logger.info(
            "investment analysis completed | response_chars: %d",
            len(raw),
        )
        return result

    # ------------------------------------------------------------------ #
    # Orchestration steps — each owns exactly one failure mode.
    # ------------------------------------------------------------------ #

    def _build_prompt(self, question: str, evidence: Any) -> Any:
        """Build the prompt using the injected prompt builder.

        Returns a PromptConstructionResult with system_prompt and user_prompt.
        """
        try:
            prompt_result = self.prompt_builder(question, evidence)
        except PromptBuildingError:
            raise
        except Exception as exc:  # unexpected builder failure -> typed error
            self.logger.error("prompt build failed | %s", type(exc).__name__)
            raise PromptBuildingError(
                f"prompt build failed: {type(exc).__name__}"
            ) from exc

        # Validate that we got a PromptConstructionResult
        if prompt_result is None:
            raise PromptBuildingError("prompt builder returned None")

        # Validate user_prompt exists and is non-empty
        user_prompt = getattr(prompt_result, "user_prompt", None)
        if user_prompt is None or not str(user_prompt).strip():
            raise PromptBuildingError("prompt builder returned an empty user_prompt")

        return prompt_result

    def _call_llm(self, prompt_result: Any) -> str:
        """Call the LLM service with the prompt result.

        Extracts system_prompt and user_prompt from the PromptConstructionResult
        and passes them to the LLM service.

        Args:
            prompt_result: PromptConstructionResult with system_prompt and user_prompt

        Returns:
            The raw LLM response text
        """
        try:
            # Extract prompts from the PromptConstructionResult
            system_prompt = getattr(prompt_result, "system_prompt", None)
            user_prompt = getattr(prompt_result, "user_prompt", None)

            # Call the LLM service with extracted prompts
            # OllamaService.generate() signature:
            #   generate(prompt, system_prompt=None, model=None, json_format=False)
            response = self.llm_service.generate(
                str(user_prompt),
                system_prompt=system_prompt,
                json_format=True,
            )

            # Extract text from OllamaResponse
            raw = response.text if hasattr(response, "text") else str(response)

        except LLMServiceError:
            self.logger.error("llm service failure during investment analysis")
            raise
        except Exception as exc:
            self.logger.error("unexpected llm error | %s", type(exc).__name__)
            raise InvestmentAnalysisError(
                f"unexpected llm error: {type(exc).__name__}"
            ) from exc
        if raw is None or not str(raw).strip():
            self.logger.error("llm returned an empty response")
            raise InvestmentAnalysisError("llm returned an empty response")
        return str(raw)

    def _parse_and_validate(self, raw: str, question: str) -> InvestorAnalysisResult:
        """Parse and validate the LLM response against the analysis contract."""
        cleaned = self._extract_json_object(self._unwrap_code_fence(raw))
        try:
            return parse_investor_analysis(cleaned, question)
        except InvalidAnalysisOutputError as exc:
            self.logger.error(
                "analysis failed | contract rejected output | %s",
                type(exc).__name__,
            )
            raise InvalidStructuredOutputError(
                f"structured output rejected: {exc}"
            ) from exc

    # ------------------------------------------------------------------ #
    # Small helpers — no I/O, no configuration.
    # ------------------------------------------------------------------ #

    @staticmethod
    def _unwrap_code_fence(text: str) -> str:
        """Local Qwen models often fence their JSON in ```json blocks."""
        match = _CODE_FENCE_RE.search(text)
        return match.group(1).strip() if match else text.strip()

    @staticmethod
    def _extract_json_object(text: str) -> str:
        """Return the first balanced {...} block; reject anything else."""
        start = text.find("{")
        if start == -1:
            raise InvalidStructuredOutputError("no json object found in response")
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        raise InvalidStructuredOutputError("unbalanced json object in response")

    @staticmethod
    def _evidence_count(evidence: Any) -> int:
        """Count evidence items from various container types."""
        if isinstance(evidence, (list, tuple)):
            return len(evidence)
        for attr in ("items", "chunks", "excerpts"):
            seq = getattr(evidence, attr, None)
            if isinstance(seq, (list, tuple)):
                return len(seq)
        if isinstance(evidence, dict):
            return len(evidence)
        return 1
