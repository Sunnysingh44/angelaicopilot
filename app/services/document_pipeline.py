"""Document processing pipeline for business documents.

Runs each document through six stages::

    checksum -> dedupe -> parse -> extract -> export -> store

This module is the single canonical implementation. The legacy
``app.pipeline.document_pipeline`` module re-exports it for backwards
compatibility and is scheduled for removal.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TypeVar

from app.core.checksum import sha256
from app.core.markdown_export import export_markdown
from app.core.metadata import DocumentMetadata, extract_metadata
from app.database.catalogue import DocumentCatalogue
from app.parsers.parser import DocumentParser

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


class PipelineError(RuntimeError):
    """A pipeline stage failed for a document.

    Attributes:
        stage: name of the failed stage ("checksum", "parse", ...)
        path:  the document being processed
        cause: the original exception (also on ``__cause__``)
    """

    def __init__(self, stage: str, path: Path, cause: BaseException) -> None:
        super().__init__(f"[{stage}] failed for {path}: {cause}")
        self.stage = stage
        self.path = path
        self.cause = cause


@dataclass
class BatchReport:
    """Aggregate outcome of :meth:`DocumentPipeline.process_documents`."""

    processed: list[DocumentMetadata] = field(default_factory=list)
    skipped: list[DocumentMetadata] = field(default_factory=list)
    failed: list[tuple[Path, PipelineError | FileNotFoundError]] = field(
        default_factory=list
    )

    @property
    def ok(self) -> bool:
        """True when no document failed."""
        return not self.failed


class DocumentPipeline:
    """Checksum, parse, export and catalogue business documents."""

    def __init__(
        self,
        database_path: str | Path,
        output_root: str | Path,
        *,
        parser: DocumentParser | None = None,
    ) -> None:
        self.parser = parser or DocumentParser()
        self.catalogue = DocumentCatalogue(Path(database_path))
        self.output_root = Path(output_root)

    # -- lifecycle -----------------------------------------------------

    def close(self) -> None:
        """Release the catalogue's database handle, if it exposes one."""
        close = getattr(self.catalogue, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> DocumentPipeline:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- public API ------------------------------------------------------

    def process_document(self, input_path: str | Path) -> DocumentMetadata:
        """Process one document end to end.

        Idempotent: a document whose checksum is already catalogued is
        returned as-is without re-parsing.

        Returns:
            The stored :class:`DocumentMetadata` — freshly created, or the
            existing catalogue record when the document was already known.

        Raises:
            FileNotFoundError: the input is missing or not a regular file.
            PipelineError: a stage (checksum/parse/extract/export/store)
                failed; the original error is on ``__cause__``.
        """
        metadata, _skipped = self._process_one(self._validate(input_path))
        return metadata

    def process_documents(self, input_paths: Iterable[str | Path]) -> BatchReport:
        """Process a batch, collecting successes *and* failures.

        A failing document never aborts the batch; inspect
        ``report.failed`` for the paths and errors that were skipped.
        """
        report = BatchReport()
        for raw_path in input_paths:
            try:
                metadata, skipped = self._process_one(self._validate(raw_path))
            except (FileNotFoundError, PipelineError) as exc:
                logger.error("Skipping %s: %s", raw_path, exc)
                report.failed.append((Path(raw_path), exc))
                continue
            (report.skipped if skipped else report.processed).append(metadata)
        return report

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _validate(input_path: str | Path) -> Path:
        """One syscall replaces the old exists() + is_file() pair."""
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"Document missing or not a regular file: {path}")
        return path

    def _process_one(self, path: Path) -> tuple[DocumentMetadata, bool]:
        """Run the full pipeline for a validated path.

        Returns ``(metadata, skipped)`` — skipped is True when the document
        was already in the catalogue and nothing was re-parsed.
        """
        logger.debug("Processing %s", path)
        checksum = self._stage("checksum", path, sha256, path)

        existing = self.catalogue.get(checksum)  # one query, not two
        if existing is not None:
            logger.info("Already catalogued (%s...): %s", checksum[:12], path.name)
            return existing, True

        result = self._stage("parse", path, self.parser.parse, path)
        metadata = self._stage("extract", path, extract_metadata, path, result)
        markdown_path = self._stage(
            "export", path, export_markdown, result.markdown, path, self.output_root
        )
        # Immutable update instead of mutating the dataclass in place.
        metadata = replace(
            metadata, checksum=checksum, markdown_path=str(markdown_path)
        )
        self._stage("store", path, self.catalogue.upsert, metadata)

        logger.info("Processed %s -> %s", path.name, markdown_path)
        return metadata, False

    def _stage(self, name: str, path: Path, fn: Callable[..., _T], *args: object) -> _T:
        """Run one stage, converting any failure into a PipelineError.

        Replaces four copy-pasted try/except-log-raise blocks; the original
        exception stays reachable via ``__cause__``.
        """
        try:
            return fn(*args)
        except Exception as exc:
            logger.error("[%s] %s: %s", name, path, exc)
            raise PipelineError(name, path, exc) from exc
