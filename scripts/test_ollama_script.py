#!/usr/bin/env python3
"""
Manual test script for Ollama service.
This script tests the Ollama interface against a local running instance.
"""

import sys

# Add the project root to the path
from pathlib import Path

from app.services.ollama import OllamaService

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_ollama_connection():
    """Test connection to local Ollama server."""
    print("Testing Ollama connection...")

    # Create service instance
    service = OllamaService()

    print(f"Using base URL: {service.base_url}")
    print(f"Using model: {service.model}")
    print(f"Using timeout: {service.timeout}s")

    try:
        # Test with a simple prompt
        prompt = (
            "Hello, Ollama! Please respond with 'Test successful' if you are working."
        )
        print(f"Sending prompt: {prompt}")

        result = service.generate(prompt)

        print(f"Model used: {result.model}")
        print(f"Response received: {result.text}")
        print(f"Response time: {result.response_time:.2f} seconds")
        print("Test successful!")
        return True

    except Exception as e:
        print(f"Error testing Ollama connection: {e}")
        return False


if __name__ == "__main__":
    success = test_ollama_connection()
    sys.exit(0 if success else 1)
