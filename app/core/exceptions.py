# File: app/core/exceptions.py
"""
Application-level exceptions for Angel Investor Copilot.
"""


class EmbeddingError(Exception):
    """Raised when an embedding operation fails."""

    pass


class AppError(Exception):
    """Base class for application errors."""


class LLMError(AppError):
    """Raised when the local LLM service fails (connection, API, or generation errors)."""
