import hashlib
import tempfile
from pathlib import Path

import pytest

# Standard import - this should work when running pytest from project root
from app.core.checksum import sha256


def test_sha256_small_file():
    """Test SHA256 calculation for a small file."""
    content = b"Hello, World!"
    with tempfile.NamedTemporaryFile(mode="wb", delete=False) as f:
        f.write(content)
        temp_path = Path(f.name)

    try:
        result = sha256(temp_path)
        expected = hashlib.sha256(content).hexdigest()
        assert result == expected
    finally:
        temp_path.unlink()


def test_sha256_empty_file():
    """Test SHA256 calculation for an empty file."""
    with tempfile.NamedTemporaryFile(mode="wb", delete=False) as f:
        temp_path = Path(f.name)

    try:
        result = sha256(temp_path)
        expected = hashlib.sha256(b"").hexdigest()
        assert result == expected
    finally:
        temp_path.unlink()


def test_sha256_large_file():
    """Test SHA256 calculation for a large file."""
    # Create a large file with repeated content
    content = b"A" * (1024 * 1024)  # 1MB of 'A' characters
    with tempfile.NamedTemporaryFile(mode="wb", delete=False) as f:
        f.write(content)
        temp_path = Path(f.name)

    try:
        result = sha256(temp_path)
        expected = hashlib.sha256(content).hexdigest()
        assert result == expected
    finally:
        temp_path.unlink()


def test_sha256_missing_file():
    """Test SHA256 calculation raises FileNotFoundError for missing file."""
    missing_path = Path("non_existent_file.txt")
    with pytest.raises(FileNotFoundError):
        sha256(missing_path)


def test_sha256_directory():
    """Test SHA256 calculation raises IsADirectoryError for directory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        with pytest.raises(IsADirectoryError):
            sha256(temp_path)
