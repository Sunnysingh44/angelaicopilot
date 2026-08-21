"""Local LLM integration for the Angel Investor Copilot.

Exposes the Ollama-backed service and its configuration; everything
else in this package is an implementation detail.
"""

from .config import LLMSettings, LocalLLMConfig
from .service import LocalLLMService

__all__ = ["LocalLLMService", "LocalLLMConfig", "LLMSettings"]
