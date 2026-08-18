"""DocumentProcessor: read a file once, hash the raw bytes, build a Document."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from .document import Document

__all__ = ["DocumentProcessor", "DocumentProcessingError"]

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 1 << 20  # 1 MiB — balances syscall count against buffer size


class DocumentProcessingError(Exception):
    """Raised when a file cannot be read or decoded into a ``Document``.

    Attributes:
        path: The file that failed.
        reason: Human-readable failure description.
        cause: The underlying exception, if any.
    """

    def __init__(
        self,
        path: Path,
        reason: str,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(f"Could not process {path}: {reason}")
        self.path = path
        self.reason = reason
        self.cause = cause


class DocumentProcessor:
    """Turns document files into ``Document`` objects.

    Stateless and thread-safe — one instance can be shared by every
    pipeline in the process.
    """

    def __init__(self, *, encoding: str = "utf-8", hash_name: str = "md5") -> None:
        """Configure the processor.

        Args:
            encoding: Codec used to decode file content.
            hash_name: Any algorithm ``hashlib.new`` accepts. ``md5`` is
                fine for dedup/integrity checksums; use ``sha256`` when
                the value must be tamper-evident.
        """
        self.encoding = encoding
        self.hash_name = hash_name

    # -- public API ---------------------------------------------------

    def process_document(self, file_path: str | Path) -> Document:
        """Read, checksum and wrap a single document file.

        Args:
            file_path: Path to a regular file.

        Returns:
            A ``Document`` with decoded content and a hex checksum
            computed over the *raw bytes on disk*.

        Raises:
            FileNotFoundError: ``file_path`` is missing or not a regular file.
            DocumentProcessingError: The file cannot be read or decoded
                with the configured encoding.
        """
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(f"Document not found or not a file: {path}")

        try:
            data, checksum = self._read_and_hash(path)
        except OSError as exc:
            raise DocumentProcessingError(path, f"unreadable: {exc}", exc) from exc

        try:
            content = data.decode(self.encoding)
        except (UnicodeDecodeError, LookupError) as exc:
            raise DocumentProcessingError(
                path, f"not decodable as {self.encoding}", exc
            ) from exc

        logger.debug(
            "Processed %s (%d bytes, %s=%s…)",
            path,
            len(data),
            self.hash_name,
            checksum[:12],
        )

        return Document(file_path=path, content=content, checksum=checksum)

    # -- internals ----------------------------------------------------

    def _read_and_hash(self, path: Path) -> tuple[bytes, str]:
        """Stream *path* in a single pass.

        Returns:
            ``(raw bytes, hex digest)`` — each chunk is fed to the hasher
            the moment it is read, so the digest is ready as soon as
            the file is.
        """
        hasher = hashlib.new(self.hash_name, usedforsecurity=False)
        chunks: list[bytes] = []

        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                hasher.update(chunk)
                chunks.append(chunk)

        return b"".join(chunks), hasher.hexdigest()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(encoding={self.encoding!r}, "
            f"hash_name={self.hash_name!r})"
        )
