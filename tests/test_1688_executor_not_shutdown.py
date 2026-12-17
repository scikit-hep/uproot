# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""Regression tests verifying user-provided executors are never shut down on close (#1688)."""

from __future__ import annotations

import concurrent.futures
import gc

import numpy as np
import skhep_testdata

import uproot
import uproot.source.futures


class _RecordingExecutor(uproot.source.futures.TrivialExecutor):
    def __init__(self):
        self.shutdown_calls = 0

    def shutdown(self, wait: bool = True):
        self.shutdown_calls += 1


def test_reusing_stdlib_executor_across_files_and_gc():
    path = skhep_testdata.data_path("uproot-Zmumu.root")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = []
        for _ in range(3):
            with uproot.open(
                path,
                decompression_executor=pool,
                interpretation_executor=pool,
            ) as directory:
                results.append(directory["events/Run"].array(library="np"))
            gc.collect()

        # Also exercise ReadOnlyFile.__del__ -> close() without a context manager.
        directory = uproot.open(
            path,
            decompression_executor=pool,
            interpretation_executor=pool,
        )
        results.append(directory["events/Run"].array(library="np"))
        del directory
        gc.collect()

        with uproot.open(
            path,
            decompression_executor=pool,
            interpretation_executor=pool,
        ) as directory:
            results.append(directory["events/Run"].array(library="np"))

        assert pool.submit(lambda: 42).result() == 42

    for arr in results[1:]:
        assert np.array_equal(arr, results[0])


def test_reusing_uproot_executor_across_files_and_gc():
    path = skhep_testdata.data_path("uproot-Zmumu.root")
    pool = uproot.source.futures.ThreadPoolExecutor(max_workers=2)
    try:
        for _ in range(3):
            with uproot.open(
                path,
                decompression_executor=pool,
                interpretation_executor=pool,
            ) as directory:
                assert directory["events/Run"].array(library="np")[0] == 148031
            gc.collect()
            assert not pool.closed
    finally:
        pool.shutdown()


def test_close_and_context_managers_do_not_shutdown_executors():
    decomp = _RecordingExecutor()
    interp = _RecordingExecutor()
    path = skhep_testdata.data_path("uproot-Zmumu.root")

    with uproot.open(
        path,
        decompression_executor=decomp,
        interpretation_executor=interp,
    ) as directory:
        assert isinstance(directory, uproot.reading.ReadOnlyDirectory)
    assert directory.closed
    assert decomp.shutdown_calls == 0
    assert interp.shutdown_calls == 0

    with uproot.open(
        f"{path}:events",
        decompression_executor=decomp,
        interpretation_executor=interp,
    ) as tree:
        assert isinstance(tree.file, uproot.reading.ReadOnlyFile)
    assert tree.closed
    assert decomp.shutdown_calls == 0
    assert interp.shutdown_calls == 0

    with uproot.reading.ReadOnlyFile(
        path,
        decompression_executor=decomp,
        interpretation_executor=interp,
    ) as file:
        assert not file.closed
    assert file.closed
    assert decomp.shutdown_calls == 0
    assert interp.shutdown_calls == 0

    file = uproot.reading.ReadOnlyFile(
        path,
        decompression_executor=decomp,
        interpretation_executor=interp,
    )
    file.close()
    assert file.closed
    del file
    gc.collect()
    assert decomp.shutdown_calls == 0
    assert interp.shutdown_calls == 0


def test_detached_model_context_manager_is_noop():
    path_hist = skhep_testdata.data_path("uproot-hepdata-example.root")
    with uproot.open(path_hist) as f:
        hist = f["hpx"]
    with hist as h:
        assert h.closed is None
