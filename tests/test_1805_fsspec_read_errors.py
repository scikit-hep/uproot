# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
FSSpecSource must convert backend read errors to OSError across all read paths
(single-range chunk(), directly raised cat_ranges()/_cat_ranges(), and WASM)
and preserve the original URL (including protocol/host) in error messages.
"""

from __future__ import annotations

import asyncio
import errno
import queue

import fsspec
import pytest
import skhep_testdata
from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.memory import MemoryFileSystem

import uproot
from uproot import CoalescedReadError


class PayloadError(Exception):
    """Not an OSError, like aiohttp.ClientPayloadError."""


DROPPED_CONNECTION = PayloadError("Response payload is not completed")


class DirectFailMemoryFileSystem(MemoryFileSystem):
    protocol = "directfailmem"
    cat_file_error = None
    cat_ranges_error = None

    @classmethod
    def _strip_protocol(cls, path):
        return super()._strip_protocol(path.removeprefix(f"{cls.protocol}://"))

    def cat_file(self, path, *args, **kwargs):
        if self.cat_file_error is not None:
            raise self.cat_file_error
        return super().cat_file(path, *args, **kwargs)

    def cat_ranges(self, paths, starts, ends, **kwargs):
        if self.cat_ranges_error is not None:
            raise self.cat_ranges_error
        return super().cat_ranges(paths, starts, ends, **kwargs)


class DirectFailAsyncFileSystem(AsyncFileSystem):
    protocol = "directfailasync"
    data = b""
    error = None

    async def _info(self, path, **kwargs):
        return {"name": path, "size": len(self.data), "type": "file"}

    async def _cat_file(self, path, start=None, end=None, **kwargs):
        return self.data[start:end]

    async def _cat_ranges(self, paths, starts, ends, **kwargs):
        if self.error is not None:
            raise self.error
        return await super()._cat_ranges(paths, starts, ends, **kwargs)


class HostStrippingFileSystem(MemoryFileSystem):
    """Simulates fsspec-xrootd stripping protocol and host in _strip_protocol."""

    protocol = "failinghost1805"
    cat_file_error = None
    cat_ranges_error = None

    @classmethod
    def _strip_protocol(cls, path):
        rest = path.removeprefix(f"{cls.protocol}://")
        _, _, subpath = rest.partition("/")
        return "/" + subpath.lstrip("/")

    def cat_file(self, path, *args, **kwargs):
        if self.cat_file_error is not None:
            raise self.cat_file_error
        return super().cat_file(path, *args, **kwargs)

    def cat_ranges(self, paths, starts, ends, **kwargs):
        if self.cat_ranges_error is not None:
            raise self.cat_ranges_error
        return super().cat_ranges(paths, starts, ends, **kwargs)


@pytest.fixture
def zmumu_data():
    with open(skhep_testdata.data_path("uproot-Zmumu.root"), "rb") as f:
        return f.read()


@pytest.fixture
def direct_fail_file(zmumu_data):
    fsspec.register_implementation(
        DirectFailMemoryFileSystem.protocol, DirectFailMemoryFileSystem, clobber=True
    )
    path = "/test_1805/Zmumu.root"
    fs = DirectFailMemoryFileSystem()
    fs.pipe_file(path, zmumu_data)
    yield f"{DirectFailMemoryFileSystem.protocol}://{path}"
    DirectFailMemoryFileSystem.cat_file_error = None
    DirectFailMemoryFileSystem.cat_ranges_error = None
    fs.rm(path)


@pytest.fixture
def direct_fail_async_file(zmumu_data):
    fsspec.register_implementation(
        DirectFailAsyncFileSystem.protocol, DirectFailAsyncFileSystem, clobber=True
    )
    DirectFailAsyncFileSystem.data = zmumu_data
    yield f"{DirectFailAsyncFileSystem.protocol}:///test_1805/Zmumu.root"
    DirectFailAsyncFileSystem.data = b""
    DirectFailAsyncFileSystem.error = None


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (DROPPED_CONNECTION, CoalescedReadError),
        (
            FileNotFoundError(errno.ENOENT, "No such file", "/some/file.root"),
            FileNotFoundError,
        ),
        (asyncio.CancelledError("cancelled"), CoalescedReadError),
    ],
)
def test_chunk_converts_cat_file_errors(direct_fail_file, original, expected):
    with uproot.source.fsspec.FSSpecSource(direct_fail_file) as source:
        DirectFailMemoryFileSystem.cat_file_error = original
        with pytest.raises(expected, match="bytes 0:8") as excinfo:
            source.chunk(0, 8)

    assert type(excinfo.value) is expected
    assert excinfo.value.__cause__ is original
    assert getattr(excinfo.value, "coalesced_read", False)
    assert direct_fail_file in str(excinfo.value)


def test_chunks_converts_directly_raised_cat_ranges_error(direct_fail_file):
    with uproot.open(direct_fail_file, handler=uproot.source.fsspec.FSSpecSource) as f:
        tree = f["events"]
        DirectFailMemoryFileSystem.cat_ranges_error = DROPPED_CONNECTION
        with pytest.raises(CoalescedReadError, match=r"Zmumu\.root") as excinfo:
            tree.arrays(["px1", "py1"], library="np")

    assert excinfo.value.__cause__ is DROPPED_CONNECTION
    assert getattr(excinfo.value, "coalesced_read", False)
    assert direct_fail_file in str(excinfo.value)


def test_chunks_converts_directly_raised_async_cat_ranges_error(direct_fail_async_file):
    with uproot.open(
        direct_fail_async_file, handler=uproot.source.fsspec.FSSpecSource
    ) as f:
        tree = f["events"]
        DirectFailAsyncFileSystem.error = DROPPED_CONNECTION
        with pytest.raises(CoalescedReadError, match=r"Zmumu\.root") as excinfo:
            tree.arrays(["px1", "py1"], library="np")

    assert excinfo.value.__cause__ is DROPPED_CONNECTION
    assert direct_fail_async_file in str(excinfo.value)


def test_chunks_converts_wasm_directly_raised_cat_ranges_error(
    direct_fail_file, monkeypatch
):
    with uproot.source.fsspec.FSSpecSource(direct_fail_file) as source:
        monkeypatch.setattr(uproot._util, "wasm", True)
        DirectFailMemoryFileSystem.cat_ranges_error = DROPPED_CONNECTION
        (chunk,) = source.chunks([(0, 40)], queue.Queue())
        with pytest.raises(CoalescedReadError, match="bytes 0:40") as excinfo:
            chunk.wait()

    assert excinfo.value.__cause__ is DROPPED_CONNECTION
    assert direct_fail_file in str(excinfo.value)


@pytest.mark.parametrize("open_files", [True, False])
@pytest.mark.parametrize("allowed", [True, (PayloadError,)])
def test_direct_cat_ranges_raise_in_dask_report(direct_fail_file, allowed, open_files):
    dask = pytest.importorskip("dask")
    pytest.importorskip("dask_awkward")
    collection, report = uproot.dask(
        {direct_fail_file: "events"},
        library="ak",
        open_files=open_files,
        allow_read_errors_with_report=allowed,
        handler=uproot.source.fsspec.FSSpecSource,
    )
    DirectFailMemoryFileSystem.cat_ranges_error = DROPPED_CONNECTION
    _, creport = dask.compute(collection, report, scheduler="synchronous")

    assert creport[0].exception == "CoalescedReadError"
    assert direct_fail_file in creport[0].message


def test_error_preserves_original_url_host(zmumu_data):
    fsspec.register_implementation(
        HostStrippingFileSystem.protocol, HostStrippingFileSystem, clobber=True
    )
    url = "failinghost1805://cache1.example/test_1805/Zmumu.root"
    fs = HostStrippingFileSystem()
    fs.pipe_file("/test_1805/Zmumu.root", zmumu_data)
    try:
        with uproot.source.fsspec.FSSpecSource(url) as source:
            HostStrippingFileSystem.cat_file_error = DROPPED_CONNECTION
            with pytest.raises(CoalescedReadError, match="bytes 0:8") as exc_single:
                source.chunk(0, 8)
            assert "cache1.example" in str(exc_single.value)

            HostStrippingFileSystem.cat_file_error = None
            HostStrippingFileSystem.cat_ranges_error = DROPPED_CONNECTION
            (chunk,) = source.chunks([(0, 40)], queue.Queue())
            with pytest.raises(CoalescedReadError, match="bytes 0:40") as exc_batch:
                chunk.wait()
            assert "cache1.example" in str(exc_batch.value)
    finally:
        HostStrippingFileSystem.cat_file_error = None
        HostStrippingFileSystem.cat_ranges_error = None
        fs.rm("/test_1805/Zmumu.root")
