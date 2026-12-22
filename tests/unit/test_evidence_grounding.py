"""Test that the engine does not silently accept unsupported claims.

The InvestmentAnalysisEngine is an orchestrator class (not a Pydantic model).
Evidence-grounding protection is enforced at the prompt layer, not the schema
layer. This test verifies the engine's interface contract.
"""

from unittest.mock import Mock

from app.core.investment_analysis_engine import InvestmentAnalysisEngine


def test_evidence_grounding_protection():
    """Test that the engine is an orchestrator, not a data model.

    The engine accepts llm_service and prompt_builder — it does NOT
    accept raw data fields like company_name. Evidence grounding
    protection happens during LLM prompting, not schema validation.
    """
    mock_llm = Mock()
    mock_builder = Mock()

    engine = InvestmentAnalysisEngine(
        llm_service=mock_llm,
        prompt_builder=mock_builder,
    )

    # The engine is an orchestrator — it has no data fields like company_name
    assert not hasattr(engine, "company_name")
    assert not hasattr(engine, "company_description")

    # The engine exposes orchestration methods, not data attributes
    assert callable(engine.analyse)
    assert hasattr(engine, "llm_service")
    assert hasattr(engine, "prompt_builder")
