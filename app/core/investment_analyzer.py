import logging

from pydantic import ValidationError


def run_investment_analysis(chunks, company_name):
    from app.core.investment_analysis_engine import InvestmentAnalysisEngine
    from app.core.prompt_builder import (
        build_investment_analysis_prompt,
    )
    from app.llm.service import LocalLLMService

    # Build prompt with strict schema
    prompt = build_investment_analysis_prompt(chunks, company_name)

    # Get LLM response using structured generation
    llm_service = LocalLLMService()

    try:
        # First attempt with native JSON format
        parsed_json = llm_service.generate_json(prompt)
    except Exception as e:
        logging.error(f"LLM output incomplete against the contract; retrying once: {e}")
        # Retry with more explicit instructions
        retry_prompt = f"""{prompt}

CRITICAL: Your previous response may have contained invalid fields.
RETURN ONLY the JSON object with EXACTLY these fields and NO others:
- company_name
- company_description
- product_technology
- market_opportunity
- competitive_advantage
- business_model
- traction
- team_strength
- financial_health
- funding_status
- ip_position
- regulatory_considerations
- risk_factors
- growth_prospects
- investment_thesis
- due_diligence_gaps
- evidence_provenance

NO scoring fields, NO reasoning fields, NO numbered fields, NO additional fields."""

        try:
            parsed_json = llm_service.generate_json(retry_prompt)
        except Exception as retry_error:
            logging.error(
                f"Retry also incomplete; strict validation will decide: {retry_error}"
            )
            raise

    # Validate against InvestmentAnalysisEngine schema
    try:
        investment_analysis = InvestmentAnalysisEngine(**parsed_json)
        return investment_analysis
    except ValidationError as e:
        # Format error message to show unexpected fields clearly
        errors = e.errors()
        unexpected_fields = []

        for error in errors:
            if error.get("type") == "extra_forbidden" or "extra" in str(
                error.get("msg", "")
            ):
                # Extract field name from error
                loc = error.get("loc", [])
                if loc:
                    field_name = loc[0] if isinstance(loc[0], str) else str(loc[0])
                    unexpected_fields.append(field_name)

        if unexpected_fields:
            print("structured output rejected:")
            print("unexpected top-level fields:")
            for field in set(unexpected_fields):  # Remove duplicates
                print(f"{field},")

        raise
