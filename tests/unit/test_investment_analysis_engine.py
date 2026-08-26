import json
from unittest.mock import Mock

import pytest

from app.core.exceptions import (
    InvalidStructuredOutputError,
    InvestmentAnalysisError,
    LLMServiceError,
    PromptBuildingError,
)
from app.core.investment_analysis_engine import (
    InvestmentAnalysisEngine,
)
from app.rag.structured_analysis_contract import (
    ANALYSIS_SECTIONS,
    InvestorAnalysisResult,
    OverallAssessment,
    analysis_to_dict,
    validate_investor_analysis,
)

QUESTION = "Is Example Ltd a credible angel investment opportunity?"


def _empty_section():
    """A legal-but-empty section (empty == insufficient evidence, which is valid)."""
    return {"facts": [], "analysis": [], "missing": [], "source_refs": []}


def _valid_payload():
    """Build a payload satisfying the full Task 022 contract (all 16 sections)."""
    payload = {name: _empty_section() for name in ANALYSIS_SECTIONS}
    payload["financials"]["facts"] = [
        "Example Ltd reported revenue of £500,000 in FY2025."
    ]
    payload["traction"]["facts"] = ["Management forecasts revenue of £1.2m in FY2026."]
    payload["overall_assessment"] = OverallAssessment.PROMISING.value
    return payload


class TestInvestmentAnalysisEngine:
    """Unit tests for InvestmentAnalysisEngine"""

    @pytest.fixture
    def mock_llm_service(self):
        return Mock()

    @pytest.fixture
    def mock_prompt_builder(self):
        # The Task 022 builder is a plain function
        # (construct_investor_analysis_prompt), so the mock is a callable.
        return Mock()

    @pytest.fixture
    def engine(self, mock_llm_service, mock_prompt_builder):
        return InvestmentAnalysisEngine(
            llm_service=mock_llm_service, prompt_builder=mock_prompt_builder
        )

    def test_engine_initializes_correctly(self, mock_llm_service, mock_prompt_builder):
        """Test that the engine initializes correctly"""
        engine = InvestmentAnalysisEngine(
            llm_service=mock_llm_service, prompt_builder=mock_prompt_builder
        )

        assert engine.llm_service == mock_llm_service
        assert engine.prompt_builder == mock_prompt_builder
        assert engine.logger is not None

    def test_engine_uses_existing_investor_analysis_prompt_builder(
        self, engine, mock_prompt_builder
    ):
        """Test that the engine uses the existing investor-analysis prompt builder"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = json.dumps(_valid_payload())

        engine.analyse(QUESTION, evidence)

        mock_prompt_builder.assert_called_once_with(QUESTION, evidence)

    def test_engine_passes_generated_prompt_to_existing_llm_service(
        self, engine, mock_prompt_builder
    ):
        """Test that the engine passes the generated prompt to the existing LLM service"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}
        generated_prompt = "Generated prompt"

        mock_prompt_builder.return_value = generated_prompt
        engine.llm_service.generate.return_value = json.dumps(_valid_payload())

        engine.analyse(QUESTION, evidence)

        engine.llm_service.generate.assert_called_once_with(generated_prompt)

    def test_engine_uses_configured_model_service_correctly(
        self, engine, mock_prompt_builder
    ):
        """Test that the engine uses the configured model/service correctly"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = json.dumps(_valid_payload())

        result = engine.analyse(QUESTION, evidence)

        # Verify that the service was called and result processed
        assert isinstance(result, InvestorAnalysisResult)

    def test_valid_structured_output_converted_to_investment_analysis_model(
        self, engine, mock_prompt_builder
    ):
        """Test that valid structured LLM output is converted into the analysis contract"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = json.dumps(_valid_payload())

        result = engine.analyse(QUESTION, evidence)

        assert isinstance(result, InvestorAnalysisResult)
        assert result.overall_assessment == OverallAssessment.PROMISING
        assert result.question == QUESTION
        assert (
            "Example Ltd reported revenue of £500,000 in FY2025."
            in result.section("financials").facts
        )

    def test_valid_analysis_containing_insufficient_evidence_accepted(
        self, engine, mock_prompt_builder
    ):
        """Test that valid analysis containing 'insufficient evidence' is accepted"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        payload = {name: _empty_section() for name in ANALYSIS_SECTIONS}
        payload["overall_assessment"] = OverallAssessment.INSUFFICIENT_EVIDENCE.value

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = json.dumps(payload)

        result = engine.analyse(QUESTION, evidence)

        assert isinstance(result, InvestorAnalysisResult)
        assert result.overall_assessment == OverallAssessment.INSUFFICIENT_EVIDENCE
        assert validate_investor_analysis(result) == []

    def test_empty_llm_response_raises_appropriate_exception(
        self, engine, mock_prompt_builder
    ):
        """Test that empty LLM response raises the appropriate exception"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = ""

        with pytest.raises(InvestmentAnalysisError):
            engine.analyse(QUESTION, evidence)

    def test_malformed_json_raises_appropriate_exception(
        self, engine, mock_prompt_builder
    ):
        """Test that malformed JSON raises the appropriate exception"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = "{invalid json"

        with pytest.raises(InvalidStructuredOutputError):
            engine.analyse(QUESTION, evidence)

    def test_structurally_invalid_analysis_raises_validation_exception(
        self, engine, mock_prompt_builder
    ):
        """Test that structurally invalid analysis raises the appropriate validation exception"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        # Valid JSON object, but the contract's 16 sections are missing.
        invalid_response = {"overall_assessment": "promising"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = json.dumps(invalid_response)

        with pytest.raises(InvalidStructuredOutputError):
            engine.analyse(QUESTION, evidence)

    def test_invalid_enum_category_values_rejected(self, engine, mock_prompt_builder):
        """Test that invalid enum/category values are rejected"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        payload = _valid_payload()
        payload["overall_assessment"] = "galactic"  # not an OverallAssessment value

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = json.dumps(payload)

        with pytest.raises(InvalidStructuredOutputError):
            engine.analyse(QUESTION, evidence)

    def test_llm_service_failure_propagated_translated_appropriately(
        self, engine, mock_prompt_builder
    ):
        """Test that LLM service failure is propagated/translated appropriately"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.side_effect = LLMServiceError("Ollama unavailable")

        with pytest.raises(LLMServiceError):
            engine.analyse(QUESTION, evidence)

    def test_prompt_building_failure_handled_correctly(
        self, mock_llm_service, mock_prompt_builder
    ):
        """Test that prompt-building failure is handled correctly"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.side_effect = PromptBuildingError("Template not found")

        engine = InvestmentAnalysisEngine(
            llm_service=mock_llm_service, prompt_builder=mock_prompt_builder
        )

        with pytest.raises(PromptBuildingError):
            engine.analyse(QUESTION, evidence)

    def test_unexpected_exceptions_not_silently_swallowed(
        self, mock_llm_service, mock_prompt_builder
    ):
        """Test that unexpected exceptions are not silently swallowed"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        engine = InvestmentAnalysisEngine(
            llm_service=mock_llm_service, prompt_builder=mock_prompt_builder
        )

        engine.llm_service.generate.side_effect = RuntimeError("Unexpected error")

        with pytest.raises(InvestmentAnalysisError):
            engine.analyse(QUESTION, evidence)

    def test_engine_does_not_perform_rag_retrieval_itself(
        self, engine, mock_prompt_builder
    ):
        """Test that the engine does not perform RAG retrieval itself"""
        assert not hasattr(engine, "retrieve")
        assert not hasattr(engine, "search")
        assert not hasattr(engine, "query_vector_store")

    def test_engine_does_not_call_qdrant_directly(self, engine, mock_prompt_builder):
        """Test that the engine does not call Qdrant directly"""
        assert not hasattr(engine, "qdrant_client")
        assert not hasattr(engine, "vector_store")

    def test_engine_does_not_access_sqlite_directly(self, engine, mock_prompt_builder):
        """Test that the engine does not access SQLite directly"""
        assert not hasattr(engine, "sqlite_connection")
        assert not hasattr(engine, "database")

    def test_engine_does_not_parse_documents(self, engine, mock_prompt_builder):
        """Test that the engine does not parse documents"""
        assert not hasattr(engine, "parse_document")
        assert not hasattr(engine, "extract_text_from_pdf")
        assert not hasattr(engine, "process_file")

    def test_engine_does_not_perform_embeddings(self, engine, mock_prompt_builder):
        """Test that the engine does not perform embeddings"""
        assert not hasattr(engine, "create_embedding")
        assert not hasattr(engine, "calculate_similarity")

    def test_engine_does_not_calculate_investment_scores(
        self, engine, mock_prompt_builder
    ):
        """Test that the engine does not calculate investment scores"""
        assert not hasattr(engine, "calculate_score")
        assert not hasattr(engine, "rank_investment")

    def test_engine_does_not_generate_final_recommendation(
        self, engine, mock_prompt_builder
    ):
        """Test that the engine does not generate a final INVEST/DO NOT INVEST recommendation"""
        # The engine returns the contract result produced by the LLM output;
        # the engine itself never computes a verdict.
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = json.dumps(_valid_payload())

        result = engine.analyse(QUESTION, evidence)

        assert isinstance(result, InvestorAnalysisResult)
        # OverallAssessment is deliberately not a verdict and not a score.
        assert result.overall_assessment == OverallAssessment.PROMISING

    def test_engine_returns_validated_investment_analysis_object(
        self, engine, mock_prompt_builder
    ):
        """Test that the engine returns the validated analysis contract object"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = json.dumps(_valid_payload())

        result = engine.analyse(QUESTION, evidence)

        assert isinstance(result, InvestorAnalysisResult)
        assert validate_investor_analysis(result) == []
        assert set(result.sections) == set(ANALYSIS_SECTIONS)

    def test_engine_does_not_log_full_prompt(self, engine, mock_prompt_builder, caplog):
        """Test that the engine does not log the full prompt"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = (
            "This is a very long prompt with sensitive information"
        )
        engine.llm_service.generate.return_value = json.dumps(_valid_payload())

        with caplog.at_level("INFO"):
            engine.analyse(QUESTION, evidence)

        assert (
            "This is a very long prompt with sensitive information" not in caplog.text
        )

    def test_engine_does_not_log_full_llm_response(
        self, engine, mock_prompt_builder, caplog
    ):
        """Test that the engine does not log the full LLM response"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        response_str = json.dumps(_valid_payload()) + " with additional sensitive data"

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = response_str

        with caplog.at_level("INFO"):
            engine.analyse(QUESTION, evidence)

        assert "with additional sensitive data" not in caplog.text

    def test_same_mocked_input_produces_same_structured_result(
        self, engine, mock_prompt_builder
    ):
        """Test that the same mocked input produces the same structured result"""
        evidence = {"company": "Test Ltd", "revenue": "£500k"}

        mock_prompt_builder.return_value = "Generated prompt"
        engine.llm_service.generate.return_value = json.dumps(_valid_payload())

        result1 = engine.analyse(QUESTION, evidence)
        result2 = engine.analyse(QUESTION, evidence)

        assert result1 == result2
        assert analysis_to_dict(result1) == analysis_to_dict(result2)
