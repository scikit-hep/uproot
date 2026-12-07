# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""Regression tests for ThreadPoolExecutor.shutdown during interpreter finalization (#1866)."""

from __future__ import annotations

import subprocess
import sys

import skhep_testdata

import uproot.source.futures


def test_shutdown_skips_join_when_finalizing(monkeypatch):
    executor = uproot.source.futures.ThreadPoolExecutor(1)

    def fail_join(self, timeout=None):
        raise AssertionError("worker.join() must not be called during finalization")

    with monkeypatch.context() as m:
        m.setattr(sys, "is_finalizing", lambda: True)
        m.setattr(uproot.source.futures.Worker, "join", fail_join)
        executor.shutdown()
        # a second shutdown must not enqueue another sentinel
        executor.shutdown()

    assert executor.closed
    for worker in executor.workers:
        worker.join(timeout=10)
        assert not worker.is_alive()
    # the worker consumed its one sentinel; an extra one would still be queued
    assert executor._work_queue.empty()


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
