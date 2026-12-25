import hashlib
import os
from pathlib import Path

_MAX_NAME_BYTES = 255  # filename limit on common filesystems


def path_id(path: Path) -> str:
    """
    Return a stable identifier for a file or directory location.

    Args:
        path: Relative or absolute path; it is resolved first.

    Returns:
        16 hex characters of the SHA-256 of the resolved path.
    """
    return hashlib.sha256(os.fsencode(path.resolve())).hexdigest()[:16]


def _require_content(markdown: str) -> None:
    if not markdown:
        raise ValueError("Markdown content cannot be empty")

    if not markdown.strip():
        raise ValueError("Markdown content cannot contain only whitespace")


def _output_name(source: Path) -> str:
    # The path hash keeps sources apart when their mirrored folders coincide.
    tail = f"{source.suffix}.{path_id(source)}.md"
    stem = source.stem
    while len(stem) > 1 and len(os.fsencode(stem + tail)) > _MAX_NAME_BYTES:
        stem = stem[:-1]  # whole characters, so UTF-8 is never split
    if len(os.fsencode(stem + tail)) > _MAX_NAME_BYTES:
        raise ValueError(
            f"Cannot export {source}: its extension is too long to fit an export "
            f"filename of {_MAX_NAME_BYTES} bytes. Rename the source file."
        )
    return stem + tail


def write_markdown(markdown: str, output_file: Path) -> Path:
    """
    Write markdown to exactly output_file, creating parent directories.

    Use this only for a destination the caller has chosen. Exports of
    source documents go through export_markdown.

    Args:
        markdown: Content to write.
        output_file: Destination file.

    Returns:
        The destination file.

    Raises:
        ValueError: If the markdown is blank.
    """
    _require_content(markdown)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(markdown, encoding="utf-8")
    return output_file


def export_markdown(markdown: str, original_path: Path, output_root: Path) -> Path:
    """
    Export markdown content to a file mirroring original_path's directory
    structure under output_root. The name keeps the source extension
    and adds a path hash (deck.pdf -> deck.pdf.<hash>.md), shortening
    long stems to fit.

    Raises:
        ValueError: If the markdown is blank, the path has no filename, or
            its extension is too long for an export filename.
    """
    _require_content(markdown)

    if not original_path.name:
        raise ValueError("Original path must have a filename")

    # Get the full paths
    full_original_path = original_path.resolve()
    full_output_root = output_root.resolve()

    output_name = _output_name(full_original_path)

    # Determine the directory structure to mirror under output_root.
    # Anchor it to the closest common ancestor of the source file and the
    # output root (the source tree is typically a sibling of output_root).
    if full_original_path.parent == full_output_root:
        rel_parts: tuple[str, ...] = ()
    else:
        common_root = os.path.commonpath([full_original_path.parent, full_output_root])
        rel_parts = full_original_path.parent.relative_to(common_root).parts

    if rel_parts:
        output_file = full_output_root.joinpath(*rel_parts, output_name)
    else:
        # File sits directly at the source root — no company directory.
        output_file = full_output_root / "Unknown Company" / output_name

    return write_markdown(markdown, output_file)
