import json
import logging
import os
import re
from typing import Any, Dict

import ollama


class LLMService:
    def __init__(self):
        self.model = os.getenv("OLLAMA_MODEL", "qwen3-coder:30b")

    def generate(self, prompt: str) -> str:
        response = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.0},  # Lower temperature for consistency
        )
        return response["message"]["content"]

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        """Generate structured JSON output with strict schema compliance"""
        try:
            # Use native JSON format to enforce structure
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                format="json",  # Native JSON format support
                options={"temperature": 0.0},
            )
            content = response["message"]["content"].strip()

            # Parse the JSON directly
            result = json.loads(content)
            return result
        except Exception as e:
            logging.warning(
                f"Native JSON format failed: {e}, falling back to manual parsing"
            )
            # Fallback to manual parsing if native JSON fails
            raw_response = self.generate(prompt)
            return self._extract_json_safely(raw_response)

    def _extract_json_safely(self, response_text: str) -> Dict[str, Any]:
        """Extract JSON from response with multiple fallback strategies"""
        # Try direct parsing first
        try:
            return json.loads(response_text.strip())
        except json.JSONDecodeError:
            pass

        # Look for JSON in markdown blocks
        patterns = [
            r"```(?:json)?\s*(\{.*?\})\s*```",  # Standard markdown block
            r"\{.*\}",  # First JSON-like object
        ]

        for pattern in patterns:
            matches = re.findall(pattern, response_text, re.DOTALL)
            for match in matches:
                try:
                    return json.loads(match)
                except json.JSONDecodeError:
                    continue

        raise ValueError(
            f"Could not extract valid JSON from response: {response_text[:200]}..."
        )
