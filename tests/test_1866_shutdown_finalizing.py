# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""Regression tests for ThreadPoolExecutor.shutdown during interpreter finalization (#1866)."""

from __future__ import annotations

import subprocess
import sys

import pytest
import skhep_testdata

import uproot.source.futures


class _DummyResource:
    file_path = "dummy"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


@pytest.mark.parametrize("use_resources", [False, True])
def test_shutdown_skips_join_when_finalizing(monkeypatch, use_resources):
    if use_resources:
        executor = uproot.source.futures.ResourceThreadPoolExecutor([_DummyResource()])
    else:
        executor = uproot.source.futures.ThreadPoolExecutor(1)

    join_calls = 0

    def fail_join(self, timeout=None):
        nonlocal join_calls
        join_calls += 1
        raise AssertionError("worker.join() must not be called during finalization")

    orig_join = uproot.source.futures.Worker.join
    monkeypatch.setattr(sys, "is_finalizing", lambda: True)
    monkeypatch.setattr(uproot.source.futures.Worker, "join", fail_join)

    executor.shutdown()
    # Calling shutdown() again should be a no-op and not re-enqueue sentinels.
    executor.shutdown()

    assert executor.closed
    assert join_calls == 0

    # Clean up the worker thread normally after restoring join/is_finalizing.
    monkeypatch.setattr(uproot.source.futures.Worker, "join", orig_join)
    monkeypatch.setattr(sys, "is_finalizing", lambda: False)
    for worker in executor.workers:
        worker.join(timeout=10)
        assert not worker.is_alive()


def test_shutdown_wait_false(monkeypatch):
    executor = uproot.source.futures.ThreadPoolExecutor(1)
    join_calls = 0
    orig_join = uproot.source.futures.Worker.join

    def count_join(self, timeout=None):
        nonlocal join_calls
        join_calls += 1
        return orig_join(self, timeout=timeout)

    monkeypatch.setattr(uproot.source.futures.Worker, "join", count_join)
    executor.shutdown(wait=False)
    assert executor.closed
    assert join_calls == 0

    for worker in executor.workers:
        orig_join(worker, timeout=10)
        assert not worker.is_alive()


def test_open_file_object_exits_cleanly():
    path = skhep_testdata.data_path("uproot-Zmumu.root")
    code = (
        f"import uproot; f = uproot.open(open({path!r}, 'rb')); print('python exiting')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "python exiting" in proc.stdout
    assert "Exception ignored" not in proc.stderr
    assert "PythonFinalizationError" not in proc.stderr
