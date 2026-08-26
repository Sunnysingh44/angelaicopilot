import json
from unittest.mock import Mock

import pytest

from app.core.investment_analysis_engine import (
    InvestmentAnalysisEngine,
)
from app.rag.evidence import EvidenceItem
from app.rag.investor_analysis_prompt_builder import (
    construct_investor_analysis_prompt,
)
from app.rag.structured_analysis_contract import (
    ANALYSIS_SECTIONS,
    InvestorAnalysisResult,
    OverallAssessment,
)

QUESTION = "What is your assessment of this investment opportunity?"


def _evidence_items():
    """Small deterministic evidence (Example Ltd fixture from the Task 023 spec).

    Built with the REAL Task 019 EvidenceItem model. The Task 022 builder
    expects a Sequence[EvidenceItem] — upstream callers pass
    ``evidence_package.items`` from an assembled EvidencePackage.
    """
    return [
        EvidenceItem(
            chunk_text="Example Ltd reported revenue of £500,000 in FY2025.",
            chunk_id="chunk-001",
            document_checksum="sha256:example-fy2025",
            filename="example_ltd_fy2025.pdf",
            company="Example Ltd",
        ),
        EvidenceItem(
            chunk_text="Management forecasts revenue of £1.2m in FY2026.",
            chunk_id="chunk-002",
            document_checksum="sha256:example-fy2025",
            filename="example_ltd_fy2025.pdf",
            company="Example Ltd",
        ),
    ]


def _valid_payload():
    payload = {
        name: {"facts": [], "analysis": [], "missing": [], "source_refs": []}
        for name in ANALYSIS_SECTIONS
    }
    payload["financials"]["facts"] = [
        "Example Ltd reported revenue of £500,000 in FY2025."
    ]
    payload["traction"]["facts"] = ["Management forecasts revenue of £1.2m in FY2026."]
    payload["overall_assessment"] = OverallAssessment.PROMISING.value
    return payload


class TestInvestmentAnalysisEngineIntegration:
    """Lightweight integration tests for InvestmentAnalysisEngine.

    Real: the engine, the Task 022 prompt builder function, the Task 019
    EvidenceItem model and the Task 022 analysis contract.
    Mocked: the LLM service only (the external boundary).
    """

    @pytest.fixture
    def mock_llm_service(self):
        return Mock()

    @pytest.fixture
    def engine(self, mock_llm_service):
        # The real Task 022 builder function, injected as a callable.
        return InvestmentAnalysisEngine(
            llm_service=mock_llm_service,
            prompt_builder=construct_investor_analysis_prompt,
        )

    def test_engine_integration_with_real_prompt_builder(
        self, engine, mock_llm_service
    ):
        """Engine + real builder + real contract, mocked LLM boundary."""
        mock_llm_service.generate.return_value = json.dumps(_valid_payload())

        result = engine.analyse(QUESTION, _evidence_items())

        assert isinstance(result, InvestorAnalysisResult)
        assert result.question == QUESTION
        assert result.overall_assessment == OverallAssessment.PROMISING
        assert (
            "Example Ltd reported revenue of £500,000 in FY2025."
            in result.section("financials").facts
        )

        # The real builder ran and its PromptConstructionResult reached the
        # LLM service exactly once, with both prompt halves populated.
        assert mock_llm_service.generate.call_count == 1
        (sent_prompt,), _ = mock_llm_service.generate.call_args
        assert isinstance(sent_prompt.system_prompt, str)
        assert sent_prompt.system_prompt.strip()
        assert isinstance(sent_prompt.user_prompt, str)
        assert sent_prompt.user_prompt.strip()
