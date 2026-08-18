"""Document processing pipeline with lifecycle management."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import TracebackType

from .document import Document
from .document_processor import DocumentProcessor

logger = logging.getLogger(__name__)

PathLike = str | Path


class DocumentPipeline:
    """Processes documents through a :class:`DocumentProcessor`.

    Tracks every successfully processed document and owns any temporary
    resources. Intended for use as a context manager::

        with DocumentPipeline(temp_dir="scratch/") as pipeline:
            document = pipeline.process_document("report.pdf")
    """

    def __init__(
        self,
        temp_dir: PathLike | None = None,
        *,
        processor: DocumentProcessor | None = None,
    ) -> None:
        self.temp_dir: Path | None = Path(temp_dir) if temp_dir is not None else None
        self._processor = processor or DocumentProcessor()
        self._documents: list[Document] = []

        if self.temp_dir is not None:
            self.temp_dir.mkdir(parents=True, exist_ok=True)

    # -- public API ---------------------------------------------------

    @property
    def documents(self) -> tuple[Document, ...]:
        """Read-only snapshot of the processed documents."""
        return tuple(self._documents)

    def process_document(self, path: PathLike) -> Document | None:
        """Process a single document and track it on success.

        Raises:
            FileNotFoundError: If `path` is missing or not a regular file.
        """
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Document not found: {file_path}")

        document = self._processor.process_document(file_path)

        if document is not None:
            self._documents.append(document)
            logger.info("Processed document: %s", file_path)
        else:
            logger.warning("Processor returned None for: %s", file_path)

        return document

    def process_documents(self, paths: Iterable[PathLike]) -> Iterator[Document]:
        """Lazily process a batch, yielding each successfully parsed document."""
        for path in paths:
            document = self.process_document(path)
            if document is not None:
                yield document

    # -- lifecycle ----------------------------------------------------

    def cleanup(self) -> None:
        """Drop tracked documents and remove the temporary directory."""
        self._documents.clear()
        if self.temp_dir is not None and self.temp_dir.is_dir():
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        self.temp_dir = None

    def __enter__(self) -> DocumentPipeline:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.cleanup()

    def __iter__(self) -> Iterator[Document]:
        return iter(self._documents)

    def __len__(self) -> int:
        return len(self._documents)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(documents="
            f"{len(self._documents)}, temp_dir={self.temp_dir!r})"
        )
