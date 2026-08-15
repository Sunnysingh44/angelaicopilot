import os
from pathlib import Path


def export_markdown(markdown: str, original_path: Path, output_root: Path) -> Path:
    """
    Export markdown content to a file mirroring original_path's directory
    structure under output_root, with a .md extension.
    """
    # Validate inputs
    if not markdown:
        raise ValueError("Markdown content cannot be empty")

    if not markdown.strip():
        raise ValueError("Markdown content cannot contain only whitespace")

    if not original_path.name:
        raise ValueError("Original path must have a filename")

    # Get the full paths
    full_original_path = original_path.resolve()
    full_output_root = output_root.resolve()

    # Determine the directory structure to mirror under output_root.
    # Anchor it to the closest common ancestor of the source file and the
    # output root (the source tree is typically a sibling of output_root).
    if full_original_path.parent == full_output_root:
        rel_parts: tuple[str, ...] = ()
    else:
        common_root = os.path.commonpath([full_original_path.parent, full_output_root])
        rel_parts = full_original_path.parent.relative_to(common_root).parts

    if rel_parts:
        output_file = full_output_root.joinpath(
            *rel_parts, full_original_path.stem + ".md"
        )
    else:
        # File sits directly at the source root — no company directory.
        output_file = (
            full_output_root / "Unknown Company" / (full_original_path.stem + ".md")
        )

    # Ensure the output directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Write the markdown content to the file
    output_file.write_text(markdown, encoding="utf-8")

    return output_file
