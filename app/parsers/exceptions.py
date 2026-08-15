"""Custom exceptions for the parser module."""


class FileNotFoundError(Exception):
    """Raised when a file is not found."""

    pass


class UnsupportedDocumentError(Exception):
    """Raised when a document type is not supported."""

    pass


class ParsingError(Exception):
    """Raised when document parsing fails."""

    pass
