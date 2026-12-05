# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""Regression tests for shutting down attached executors on context manager exit (#1688)."""

from __future__ import annotations

import pytest
import skhep_testdata

import uproot
import uproot.source.futures


class _RecordingExecutor(uproot.source.futures.TrivialExecutor):
    def __init__(self):
        self.shutdown_calls = 0

    def shutdown(self, wait: bool = True):
        self.shutdown_calls += 1


def test_directory_context_manager_shuts_down_executors():
    decomp = _RecordingExecutor()
    interp = _RecordingExecutor()
    path = skhep_testdata.data_path("uproot-Zmumu.root")

    with uproot.open(
        path,
        decompression_executor=decomp,
        interpretation_executor=interp,
    ) as directory:
        assert isinstance(directory, uproot.reading.ReadOnlyDirectory)
        assert decomp.shutdown_calls == 0
        assert interp.shutdown_calls == 0

    assert directory.closed
    assert decomp.shutdown_calls == 1
    assert interp.shutdown_calls == 1


def test_attached_model_context_manager_shuts_down_executors():
    decomp = _RecordingExecutor()
    interp = _RecordingExecutor()
    path = skhep_testdata.data_path("uproot-Zmumu.root")

    with uproot.open(
        f"{path}:events",
        decompression_executor=decomp,
        interpretation_executor=interp,
    ) as tree:
        assert isinstance(tree.file, uproot.reading.ReadOnlyFile)
        assert decomp.shutdown_calls == 0
        assert interp.shutdown_calls == 0

    assert tree.closed
    assert decomp.shutdown_calls == 1
    assert interp.shutdown_calls == 1


def test_detached_model_context_manager_is_noop():
    path = skhep_testdata.data_path("uproot-HZZ.root")
    with uproot.open(path) as f:
        detached_obj = f["events"].file.detached
        assert isinstance(detached_obj, uproot.reading.DetachedFile)

    path_hist = skhep_testdata.data_path("uproot-hepdata-example.root")
    with uproot.open(path_hist) as f:
        hist = f["hpx"]
    with hist as h:
        assert h.closed is None


def test_readonlyfile_exit_shuts_down_executors_even_if_source_exit_raises():
    decomp = _RecordingExecutor()
    interp = _RecordingExecutor()
    path = skhep_testdata.data_path("uproot-Zmumu.root")

    directory = uproot.open(
        path,
        decompression_executor=decomp,
        interpretation_executor=interp,
    )
    orig_exit = directory.file.source.__exit__

    def failing_exit(*args):
        orig_exit(*args)
        raise RuntimeError("boom")

    directory.file.source.__exit__ = failing_exit
    try:
        with pytest.raises(RuntimeError, match="boom"), directory:
            pass
    finally:
        directory.file.source.__exit__ = orig_exit

    assert decomp.shutdown_calls == 1
    assert interp.shutdown_calls == 1
