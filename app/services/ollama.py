# File: app/services/ollama.py

"""
Ollama LLM Interface for AngelInvestorCopilot.

This service provides a simple interface to communicate with a locally running
Ollama instance. It allows sending prompts to a configured model and receiving
generated responses.

The service supports:
- Configurable Ollama base URL
- Configurable model name
- Optional system prompts
- Model override capability
- JSON format constraint (format: "json" for structured output)
- Retry logic for transient 5xx server errors
- Proper error handling for connection and API failures
- Configurable timeout
"""

import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

import httpx
from httpx import Timeout

from app.core.exceptions import ExternalServiceError

logger = logging.getLogger(__name__)


@dataclass
class OllamaResponse:
    """Represents a response from the Ollama service."""

    text: str
    model: str
    response_time: Optional[float] = None
    # Additional fields that may be present in Ollama responses
    total_duration: Optional[int] = None
    load_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_duration: Optional[int] = None
    eval_count: Optional[int] = None
    eval_duration: Optional[int] = None


class OllamaService:
    """Simple Ollama client for AngelInvestorCopilot."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
        max_retries: int = 3,
    ):
        """
        Initialize the Ollama service.

        Args:
            base_url: Ollama API base URL (default: http://localhost:11434)
            model: Default model name (default: qwen3-coder:30b)
            timeout: Request timeout in seconds (default: 120)
            max_retries: Maximum retry attempts for transient errors (default: 3)
        """
        self.base_url = base_url or os.getenv(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen3-coder:30b")
        self.timeout = timeout or int(os.getenv("OLLAMA_TIMEOUT", "120"))
        self.max_retries = max_retries

        # Create HTTP client with timeout
        self._client = httpx.Client(
            base_url=self.base_url, timeout=Timeout(self.timeout)
        )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        json_format: bool = False,
    ) -> OllamaResponse:
        """
        Generate a response from the Ollama model.

        Args:
            prompt: The user prompt to send to the model
            system_prompt: Optional system prompt to provide context
            model: Optional model override (uses default if None)
            json_format: If True, constrain output to valid JSON via
                Ollama's top-level "format" field

        Returns:
            OllamaResponse: Response from the model

        Raises:
            ExternalServiceError: If the request fails due to connection, API, or response issues
        """
        if not prompt:
            raise ExternalServiceError("Prompt cannot be empty")

        # Use provided model or default
        model_to_use = model or self.model

        # Prepare the request payload
        payload = {
            "model": model_to_use,
            "prompt": prompt,
            "stream": False,  # Non-streaming for simplicity
        }

        # Add system prompt if provided
        if system_prompt:
            payload["system"] = system_prompt

        # Add JSON format constraint if requested
        if json_format:
            payload["format"] = "json"  # Ollama top-level field

        start_time = time.time()
        last_error: Optional[Exception] = None

        # Retry loop for transient errors
        for attempt in range(self.max_retries):
            try:
                response = self._client.post("/api/generate", json=payload)

                # 5xx server errors are transient — retry with backoff
                if response.status_code >= 500:
                    last_error = ExternalServiceError(
                        f"Ollama server error {response.status_code}: "
                        f"{response.text[:200]}"
                    )
                    if attempt < self.max_retries - 1:
                        delay = min(1.0 * (2**attempt), 10.0)
                        logger.warning(
                            "Ollama returned %d (attempt %d/%d) — retrying in %.1fs",
                            response.status_code,
                            attempt + 1,
                            self.max_retries,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    raise last_error

                # Check for other HTTP errors (4xx, etc.)
                response.raise_for_status()

                # Parse the response
                response_data = response.json()

                # Extract response text
                generated_text = response_data.get("response", "")

                # Extract timing and other metadata
                total_duration = response_data.get("total_duration")
                load_duration = response_data.get("load_duration")
                prompt_eval_count = response_data.get("prompt_eval_count")
                prompt_eval_duration = response_data.get("prompt_eval_duration")
                eval_count = response_data.get("eval_count")
                eval_duration = response_data.get("eval_duration")

                response_time = time.time() - start_time

                return OllamaResponse(
                    text=generated_text,
                    model=model_to_use,
                    response_time=response_time,
                    total_duration=total_duration,
                    load_duration=load_duration,
                    prompt_eval_count=prompt_eval_count,
                    prompt_eval_duration=prompt_eval_duration,
                    eval_count=eval_count,
                    eval_duration=eval_duration,
                )

            except httpx.RequestError as e:
                last_error = ExternalServiceError(
                    f"Failed to connect to Ollama: {str(e)}"
                )
                if attempt < self.max_retries - 1:
                    delay = min(0.5 * (2**attempt), 5.0)
                    logger.warning(
                        "Ollama connection error (attempt %d/%d): %s — retrying in %.1fs",
                        attempt + 1,
                        self.max_retries,
                        str(e),
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise last_error from e
            except httpx.HTTPStatusError as e:
                # 4xx errors are not retryable
                raise ExternalServiceError(
                    f"Ollama API error {e.response.status_code}: {e.response.text}"
                ) from e
            except KeyError as e:
                raise ExternalServiceError(
                    f"Malformed Ollama response: missing expected field {str(e)}"
                ) from e
            except ValueError as e:  # Handles JSON decode errors
                raise ExternalServiceError(
                    f"Invalid JSON response from Ollama: {str(e)}"
                ) from e
            except Exception as e:
                raise ExternalServiceError(
                    f"Unexpected error in Ollama service: {str(e)}"
                ) from e

        # Should never reach here, but just in case
        raise last_error or ExternalServiceError("Unknown error in Ollama service")

    def close(self):
        """Close the HTTP client to free resources."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Global instance for easy access
ollama_service = OllamaService()
