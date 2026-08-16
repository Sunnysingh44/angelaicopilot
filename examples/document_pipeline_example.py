"""Example usage of the DocumentPipeline.

Processes every document given on the command line and prints a summary.
Exits non-zero when any document failed.

Usage:
    python -m examples.document_pipeline_example docs/*.pdf --verbose
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from app.services.document_pipeline import DocumentPipeline


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "documents",
        nargs="*",
        default=["examples/sample.pdf"],
        type=Path,
        help="documents to process (default: examples/sample.pdf)",
    )
    cli.add_argument("--db", default=Path("data/catalogue.db"), type=Path)
    cli.add_argument("--output", default=Path("data/output"), type=Path)
    cli.add_argument("-v", "--verbose", action="store_true")
    args = cli.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s | %(message)s",
    )

    with DocumentPipeline(args.db, args.output) as pipeline:
        report = pipeline.process_documents(args.documents)

    for metadata in report.processed:
        print(
            f"processed  {metadata.filename}  ({metadata.pages}p)"
            f" -> {metadata.markdown_path}"
        )
    for metadata in report.skipped:
        print(f"skipped    {metadata.filename}  (already catalogued)")
    for path, error in report.failed:
        stage = getattr(error, "stage", "validate")
        print(f"failed     {path}  [{stage}] {error}", file=sys.stderr)

    print(
        f"\n{len(report.processed)} processed, "
        f"{len(report.skipped)} skipped, {len(report.failed)} failed"
    )
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
