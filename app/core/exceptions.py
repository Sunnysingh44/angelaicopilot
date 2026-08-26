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


"""Core exceptions for AngelInvestorCopilot."""


class AIInvestorError(Exception):
    """Base exception class for all AI Investor related errors."""

    pass


class DocumentProcessingError(AIInvestorError):
    """Raised when document processing fails."""

    pass


class EmbeddingGenerationError(AIInvestorError):
    """Raised when embedding generation fails."""

    pass


class VectorDatabaseError(AIInvestorError):
    """Raised when vector database operations fail."""

    pass


class RetrievalError(AIInvestorError):
    """Raised when document retrieval fails."""

    pass


class EvidenceAssemblyError(AIInvestorError):
    """Raised when evidence assembly fails."""

    pass


class ExternalServiceError(AIInvestorError):
    """Raised when external services (like Ollama) fail."""

    pass


class LLMServiceError(AIInvestorError):
    """Raised when the LLM service encounters an error"""

    pass


class InvalidStructuredOutputError(LLMServiceError):
    """Raised when the LLM returns invalid structured output"""

    pass


class InvestmentAnalysisError(AIInvestorError):
    """Raised when investment analysis operations fail"""

    pass


class PromptBuildingError(AIInvestorError):
    """Raised when prompt building fails"""

    pass
