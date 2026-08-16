"""Backwards-compatibility shim — the pipeline moved.

The canonical implementation lives in :mod:`app.services.document_pipeline`.
This module re-exports the public API so existing imports keep working, and
emits a :class:`DeprecationWarning` to nudge callers toward the new path.
It is scheduled for removal in the next major release.
"""

import warnings

from app.services.document_pipeline import (
    BatchReport,
    DocumentPipeline,
    PipelineError,
)

warnings.warn(
    "app.pipeline.document_pipeline is deprecated; "
    "import DocumentPipeline from app.services.document_pipeline instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["BatchReport", "DocumentPipeline", "PipelineError"]
