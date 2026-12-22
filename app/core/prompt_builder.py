import json


def build_investment_analysis_prompt(chunks, company_name):
    evidence_text = "\n\n".join([chunk.content for chunk in chunks])

    # Create strict schema specification
    schema_spec = {
        "type": "object",
        "properties": {
            "company_name": {"type": "string"},
            "company_description": {"type": "string"},
            "product_technology": {"type": "string"},
            "market_opportunity": {"type": "string"},
            "competitive_advantage": {"type": "string"},
            "business_model": {"type": "string"},
            "traction": {"type": "string"},
            "team_strength": {"type": "string"},
            "financial_health": {"type": "string"},
            "funding_status": {"type": "string"},
            "ip_position": {"type": "string"},
            "regulatory_considerations": {"type": "string"},
            "risk_factors": {"type": "string"},
            "growth_prospects": {"type": "string"},
            "investment_thesis": {"type": "string"},
            "due_diligence_gaps": {"type": "string"},
            "evidence_provenance": {"type": "object"},
        },
        "required": [
            "company_name",
            "company_description",
            "product_technology",
            "market_opportunity",
            "competitive_advantage",
            "business_model",
            "traction",
            "team_strength",
            "financial_health",
            "funding_status",
            "ip_position",
            "regulatory_considerations",
            "risk_factors",
            "growth_prospects",
            "investment_thesis",
            "due_diligence_gaps",
            "evidence_provenance",
        ],
        "additionalProperties": False,  # CRITICAL: Disallow extra fields
    }

    prompt = f"""You are an experienced angel investor analyzing startup investment opportunities.

ANALYZE the following evidence about {company_name} and provide your investment analysis.

EVIDENCE:
{evidence_text}

RETURN ONLY a JSON object that STRICTLY follows this EXACT schema:
{json.dumps(schema_spec, indent=2)}

IMPORTANT RULES:
- Return ONLY the JSON object with NO additional text, comments, or explanations
- Include NO scoring, NO reasoning fields, NO summary fields
- Include NO fields named 'scoring', 'reasoning', 'summary', or variations
- Include NO numbered or suffixed fields like 'details_1', 'reasoning_2', etc.
- Include NO chain of thought or internal reasoning
- Make NO up fields - only use the exact field names from the schema
- Base ALL statements ONLY on the provided evidence - do not use general knowledge
- If evidence is insufficient for a field, use 'Unknown' or 'Insufficient evidence'

JSON RESPONSE:"""
    return prompt
