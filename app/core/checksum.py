import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    """
    Calculate the SHA256 hash of a file.

    Args:
        path: Path to the file to hash

    Returns:
        SHA256 hash as lowercase hexadecimal string

    Raises:
        FileNotFoundError: If the file does not exist
        IsADirectoryError: If the path points to a directory
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.is_dir():
        raise IsADirectoryError(f"Path is a directory: {path}")

    try:
        sha256_hash = hashlib.sha256()
        with path.open("rb") as f:
            # Read file in chunks to avoid loading entire file into memory
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()
    except Exception as e:
        logger.error(f"Error calculating SHA256 for {path}: {e}")
        raise


def calculate_checksum(path: Path) -> str:
    """
    Calculate the MD5 hash of a file.

    Args:
        path: Path to the file to hash

    Returns:
        MD5 hash as lowercase hexadecimal string

    Raises:
        FileNotFoundError: If the file does not exist
        IsADirectoryError: If the path points to a directory
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.is_dir():
        raise IsADirectoryError(f"Path is a directory: {path}")

    try:
        md5_hash = hashlib.md5()
        with path.open("rb") as f:
            # Read file in chunks to avoid loading entire file into memory
            for chunk in iter(lambda: f.read(4096), b""):
                md5_hash.update(chunk)
        return md5_hash.hexdigest()
    except Exception as e:
        logger.error(f"Error calculating MD5 for {path}: {e}")
        raise
