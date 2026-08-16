"""Tests for app.services.document_watcher.
Conventions used across this suite
----------------------------------
* No fixed sleeps on the happy path.  Positive assertions poll with
  ``wait_until`` (5 s budget, 20 ms ticks), so fast machines finish in
  milliseconds and loaded CI machines stay green.
* The ``watched`` fixture owns the watcher lifecycle and stops it in a
  ``finally`` block — a failing assertion can never leak the observer
  thread into the next test.
* Every negative test ends with a positive control file, proving the
  watcher is alive rather than merely silent.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from unittest.mock import Mock

import pytest

from app.services.document_watcher import DocumentWatcher

CALLBACK_TIMEOUT = 5.0
POLL_INTERVAL = 0.02
SUPPORTED_EXTENSIONS = ("pdf", "docx", "pptx", "xlsx")


def wait_until(
    predicate: Callable[[], bool],
    timeout: float = CALLBACK_TIMEOUT,
    interval: float = POLL_INTERVAL,
) -> bool:
    """Poll *predicate* until it returns True or *timeout* elapses."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


@dataclass
class WatchContext:
    """Everything an event test needs, handed out by the ``watched`` fixture."""

    watch_dir: Path
    callback: Mock
    watcher: DocumentWatcher

    def wait_for_calls(self, count: int = 1) -> bool:
        """Wait until the callback has been invoked *count* times."""
        return wait_until(lambda: self.callback.call_count >= count)


@pytest.fixture
def watched(tmp_path):
    watch_dir = tmp_path / "watch"
    watch_dir.mkdir()
    callback = Mock(name="on_document")
    watcher = DocumentWatcher(watch_dir, callback)
    watcher.start()
    try:
        yield WatchContext(watch_dir=watch_dir, callback=callback, watcher=watcher)
    finally:
        watcher.stop()


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------


def test_initializes_with_valid_directory(tmp_path):
    watch_dir = tmp_path / "watch"
    watch_dir.mkdir()

    watcher = DocumentWatcher(watch_dir, Mock())
    assert watcher.watch_directory == watch_dir


def test_rejects_nonexistent_directory(tmp_path):
    missing = tmp_path / "nonexistent"

    with pytest.raises(ValueError, match="does not exist"):
        DocumentWatcher(missing, Mock())


def test_rejects_file_instead_of_directory(tmp_path):
    plain_file = tmp_path / "not-a-directory.txt"
    plain_file.touch()

    with pytest.raises(ValueError, match="not a directory"):
        DocumentWatcher(plain_file, Mock())


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------


@pytest.mark.parametrize("extension", SUPPORTED_EXTENSIONS)
def test_supported_extension_triggers_callback(watched, extension):
    document = watched.watch_dir / f"document.{extension}"
    document.touch()

    assert watched.wait_for_calls(1)
    watched.callback.assert_called_once_with(document)


@pytest.mark.parametrize("extension", SUPPORTED_EXTENSIONS)
def test_uppercase_extension_is_supported(watched, extension):
    document = watched.watch_dir / f"REPORT.{extension.upper()}"
    document.touch()

    assert watched.wait_for_calls(1)
    watched.callback.assert_called_once_with(document)


def test_nested_directory_is_monitored(watched):
    reports = watched.watch_dir / "acme" / "reports"
    reports.mkdir(parents=True)
    document = reports / "q3.pdf"
    document.touch()

    assert watched.wait_for_calls(1)
    watched.callback.assert_called_once_with(document)


def test_moved_document_is_detected(watched):
    """Red against the shipped module: it never implemented on_moved."""
    inbox = watched.watch_dir.parent / "inbox"
    inbox.mkdir()
    source = inbox / "document.pdf"
    source.touch()

    moved = watched.watch_dir / "document.pdf"
    source.rename(moved)

    assert watched.wait_for_calls(1)
    watched.callback.assert_called_once_with(moved)


def test_temp_file_renamed_to_final_name_is_detected(watched):
    """Browser-download pattern: a .part file renamed once complete."""
    partial = watched.watch_dir / "big.pdf.part"
    partial.touch()

    final = watched.watch_dir / "big.pdf"
    partial.rename(final)

    assert watched.wait_for_calls(1)
    watched.callback.assert_called_once_with(final)


def test_duplicate_events_are_delivered_once(watched):
    document = watched.watch_dir / "report.pdf"
    document.write_bytes(b"%PDF-1.7 ")
    for _ in range(3):  # create/modify noise while the writer is "busy"
        with document.open("ab") as handle:
            handle.write(b"0")

    assert watched.wait_for_calls(1)
    time.sleep(0.3)  # quiescence window: nothing further may be delivered
    watched.callback.assert_called_once_with(document)


# --------------------------------------------------------------------------
# Filtering
# --------------------------------------------------------------------------


def test_unsupported_extension_is_ignored(watched):
    (watched.watch_dir / "notes.txt").touch()

    control = watched.watch_dir / "control.pdf"
    control.touch()

    assert watched.wait_for_calls(1)
    watched.callback.assert_called_once_with(control)


@pytest.mark.parametrize("suffix", ("tmp", "part", "crdownload"))
def test_temporary_file_is_ignored(watched, suffix):
    (watched.watch_dir / f"download.{suffix}").touch()

    control = watched.watch_dir / "control.pdf"
    control.touch()

    assert watched.wait_for_calls(1)
    watched.callback.assert_called_once_with(control)


def test_hidden_and_lock_files_are_ignored(watched):
    """Red against the shipped module: its filter only knew about '.'."""
    for name in (".draft.pdf", "~$budget.docx"):
        (watched.watch_dir / name).touch()

    control = watched.watch_dir / "control.pdf"
    control.touch()

    assert watched.wait_for_calls(1)
    watched.callback.assert_called_once_with(control)


def test_file_inside_hidden_directory_is_ignored(watched):
    cache = watched.watch_dir / ".cache"
    cache.mkdir()
    (cache / "junk.pdf").touch()

    control = watched.watch_dir / "control.pdf"
    control.touch()

    assert watched.wait_for_calls(1)
    watched.callback.assert_called_once_with(control)


# --------------------------------------------------------------------------
# Lifecycle & resilience
# --------------------------------------------------------------------------


def test_stop_is_clean_and_idempotent(watched):
    watcher = watched.watcher

    watcher.stop()
    watcher.stop()  # must not raise

    # Observable proof of "stopped", with no reach into internals
    # (works whether the observer is public or private): a document
    # dropped into the directory afterwards must never be delivered.
    (watched.watch_dir / "too-late.pdf").touch()
    assert not wait_until(
        lambda: watched.callback.call_count >= 1,
        timeout=0.5,
    )


def test_callback_failure_does_not_stop_delivery(watched):
    watched.callback.side_effect = RuntimeError("boom")

    (watched.watch_dir / "first.pdf").touch()
    assert watched.wait_for_calls(1)

    # The event pipeline must survive the failing callback:
    (watched.watch_dir / "second.pdf").touch()
    assert watched.wait_for_calls(2)


def test_wait_returns_once_stopped(watched):
    waiter = threading.Thread(target=watched.watcher.wait, daemon=True)
    waiter.start()

    watched.watcher.stop()
    waiter.join(timeout=2)

    assert not waiter.is_alive()
