#!/usr/bin/env python3
"""Run the integration test suite — a thin launcher over pytest.

The previous version re-implemented a test runner by hand: a shared
temp directory, a hardcoded three-function playlist, and one blanket
``except Exception``. pytest already solves all three; this script
just points it at the suite and preserves its exit code::

    python scripts/integration/run_integration_tests.py
    python scripts/integration/run_integration_tests.py -k integrity -x

Anything after the script name is forwarded to pytest verbatim.
"""

from __future__ import annotations

import sys
from pathlib import Path

# scripts/integration/run_integration_tests.py → repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = PROJECT_ROOT / "tests" / "integration"


def main(argv: list[str] | None = None) -> int:
    """Run the integration suite and return pytest's exit code.

    Args:
        argv: pytest arguments. Defaults to ``sys.argv[1:]``, so the
            script behaves identically from the shell and from CI.

    Returns:
        0 when every test passes, 1 on failures, 2 on usage errors or
        interrupts, 3–5 on internal errors — straight from pytest.
    """
    if not TEST_DIR.is_dir():
        print(f"error: integration tests not found at {TEST_DIR}", file=sys.stderr)
        return 2

    try:
        import pytest
    except ModuleNotFoundError:
        print("error: pytest is required — `pip install pytest`", file=sys.stderr)
        return 2

    args = [str(TEST_DIR), "-v", "--tb=short", *(argv or sys.argv[1:])]
    return pytest.main(args)


if __name__ == "__main__":
    sys.exit(main())
