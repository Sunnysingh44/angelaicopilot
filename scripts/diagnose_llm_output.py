#!/usr/bin/env python3
"""Diagnostic script to inspect what the LLM actually outputs."""

import asyncio
import dataclasses
import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging

from app.llm.config import LocalLLMConfig
from app.llm.service import LocalLLMService
from app.rag.evidence import EvidenceItem
from app.rag.investor_analysis_prompt_builder import construct_investor_analysis_prompt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def main():
    """Run diagnostic analysis."""
    logger.info("=== LLM Output Diagnostic ===")

    # Create mock evidence items (just need structure)
    evidence_items = [
        EvidenceItem(
            chunk_id="test-1",
            document_checksum="abc123",
            filename="test.pdf",
            source_path="/test/test.pdf",
            document_type="pdf",
            company="TestCo",
            page="1",
            section="test",
            sheet=None,
            chunk_index=0,
            chunk_text="Test company has strong technology.",
            score=0.9,
            metadata={},
        )
    ]

    # Build prompt
    question = "Assess this company as an angel investment opportunity."
    prompt_result = construct_investor_analysis_prompt(question, evidence_items)

    logger.info(f"System prompt length: {len(prompt_result.system_prompt)}")
    logger.info(f"User prompt length: {len(prompt_result.user_prompt)}")

    # Check if scoring_signals is in the prompt
    if "scoring_signals" in prompt_result.user_prompt:
        logger.info("✓ scoring_signals IS in the prompt")
    else:
        logger.error("✗ scoring_signals is NOT in the prompt!")

    # Initialize LLM service with the correct model
    model_name = os.getenv("OLLAMA_MODEL", "qwen3-coder:30b")
    logger.info(f"OLLAMA_MODEL env var: {os.getenv('OLLAMA_MODEL', 'NOT SET')}")
    logger.info(f"Using model: {model_name}")

    # Create config with the correct model using dataclasses.replace
    default_config = LocalLLMConfig()
    logger.info(f"Config type: {type(default_config)}")

    if dataclasses.is_dataclass(default_config):
        field_names = [f.name for f in dataclasses.fields(default_config)]
        logger.info(f"Config is a dataclass with fields: {field_names}")

        # Find the model field name
        model_field = None
        for field_name in ["model_name", "model", "model_id", "name"]:
            if field_name in field_names:
                model_field = field_name
                break

        # Build replacement parameters
        replace_params = {}
        if model_field:
            logger.info(f"Found model field: {model_field}")
            replace_params[model_field] = model_name

        # Set timeout explicitly from OLLAMA_TIMEOUT env var
        if "timeout" in field_names:
            timeout_value = int(os.getenv("OLLAMA_TIMEOUT", "600"))
            replace_params["timeout"] = float(timeout_value)
            logger.info(f"Setting timeout to {timeout_value} seconds")

        if replace_params:
            config = dataclasses.replace(default_config, **replace_params)
            logger.info(f"Created new config with: {replace_params}")
        else:
            logger.warning("Could not find model or timeout fields in config dataclass")
            config = default_config
    else:
        # Not a dataclass, try to instantiate with parameters
        logger.info("Config is not a dataclass, trying direct instantiation")
        timeout_value = int(os.getenv("OLLAMA_TIMEOUT", "600"))
        try:
            config = LocalLLMConfig(model_name=model_name, timeout=float(timeout_value))
        except TypeError:
            try:
                config = LocalLLMConfig(model=model_name, timeout=float(timeout_value))
            except TypeError:
                logger.warning("Could not create config with parameters, using default")
                config = default_config

    logger.info(f"Final config: {config}")
    llm = LocalLLMService(config)

    # Call LLM
    logger.info("Calling LLM...")
    # Combine system and user prompts as the runner does
    combined_prompt = f"{prompt_result.system_prompt}\n\n{prompt_result.user_prompt}"
    response = await llm.generate(combined_prompt)

    logger.info(f"LLM response length: {len(response)}")

    # Try to parse JSON
    try:
        # Extract JSON from response
        json_start = response.find("{")
        json_end = response.rfind("}") + 1
        json_str = response[json_start:json_end]

        data = json.loads(json_str)

        logger.info("✓ Successfully parsed JSON")
        logger.info(f"Top-level keys: {list(data.keys())}")

        # Check for scoring_signals
        if "scoring_signals" in data:
            logger.info("✓ scoring_signals IS in the output")
            signals = data["scoring_signals"]
            logger.info(f"Number of categories: {len(signals)}")

            # Count unknown values
            unknown_count = 0
            total_fields = 0
            for category, category_data in signals.items():
                if "signals" in category_data:
                    for field, value in category_data["signals"].items():
                        total_fields += 1
                        if value == "unknown":
                            unknown_count += 1

            logger.info(f"Total signal fields: {total_fields}")
            logger.info(
                f"Unknown values: {unknown_count} ({unknown_count / total_fields * 100:.1f}%)"
            )

            if unknown_count == total_fields:
                logger.warning(
                    "⚠ ALL signals are 'unknown' - this will result in n/a score"
                )
            elif unknown_count > total_fields * 0.8:
                logger.warning(
                    f"⚠ {unknown_count / total_fields * 100:.1f}% of signals are 'unknown'"
                )
            else:
                logger.info("✓ Sufficient signal coverage")

        else:
            logger.error("✗ scoring_signals is NOT in the output!")
            logger.error("The LLM is not outputting scoring_signals at all")

            # Check for common variations
            variations = ["scoring", "score", "signals", "investment_signals"]
            for var in variations:
                if var in data:
                    logger.warning(
                        f"Found '{var}' instead - field name normalization should handle this"
                    )

        # Show a sample of the output
        logger.info("\n=== Sample Output (first 500 chars) ===")
        print(json_str[:500])

    except json.JSONDecodeError as e:
        logger.error(f"✗ Failed to parse JSON: {e}")
        logger.error("LLM output:")
        print(response[:1000])


if __name__ == "__main__":
    asyncio.run(main())
