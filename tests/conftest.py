"""Shared pytest configuration.

The legacy sys.path hack is gone: the package is resolved through the
'pythonpath' setting in pyproject.toml (or an editable install), so the
suite runs from any working directory without mutating sys.path.
"""

import os

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
