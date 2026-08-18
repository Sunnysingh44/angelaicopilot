#!/usr/bin/env python3
"""Document class for representing processed documents."""

from pathlib import Path
from typing import Union


class Document:
    """A document with its content and metadata."""

    def __init__(self, file_path: Union[str, Path], content: str, checksum: str):
        """Initialize a Document.

        Args:
            file_path: Path to the document file
            content: The document content
            checksum: MD5 checksum of the content
        """
        self.file_path = Path(file_path)
        self.content = content
        self.checksum = checksum

    def __repr__(self):
        """String representation of the document."""
        return f"Document(file_path='{self.file_path}', checksum='{self.checksum}')"
