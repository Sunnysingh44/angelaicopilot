"""
Tests for application exceptions.
"""

import pytest

from app.core.exceptions import EmbeddingError


def test_embedding_error():
    """Test that EmbeddingError can be raised and caught."""
    # Act & Assert
    with pytest.raises(EmbeddingError):
        raise EmbeddingError("Test embedding error")


def test_embedding_error_message():
    """Test that EmbeddingError preserves error message."""
    # Act
    try:
        raise EmbeddingError("Test message")
    except EmbeddingError as e:
        # Assert
        assert str(e) == "Test message"
