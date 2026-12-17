# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
FSSpecSource must convert backend read errors to OSError across all read paths
(single-range chunk(), directly raised cat_ranges()/_cat_ranges(), and WASM),
preserve the original URL host (without leaking credentials/query tokens), and
leave programming errors, cancellation, and local wait timeouts unchanged.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import queue
import sys

import fsspec  # noqa: F401
import pytest
import skhep_testdata
from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.memory import MemoryFileSystem

import uproot
from uproot import CoalescedReadError
from uproot.source.coalesce import SliceFuture, _sanitize_url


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
        subpath, _, _ = subpath.partition("?")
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
def direct_fail_file(zmumu_data, monkeypatch):
    monkeypatch.setitem(
        sys.modules["fsspec.registry"]._registry,
        DirectFailMemoryFileSystem.protocol,
        DirectFailMemoryFileSystem,
    )
    monkeypatch.setattr(DirectFailMemoryFileSystem, "cat_file_error", None)
    monkeypatch.setattr(DirectFailMemoryFileSystem, "cat_ranges_error", None)
    path = "/test_1805/Zmumu.root"
    fs = DirectFailMemoryFileSystem()
    fs.pipe_file(path, zmumu_data)
    yield f"{DirectFailMemoryFileSystem.protocol}://{path}"
    fs.rm(path)


@pytest.fixture
def direct_fail_async_file(zmumu_data, monkeypatch):
    monkeypatch.setitem(
        sys.modules["fsspec.registry"]._registry,
        DirectFailAsyncFileSystem.protocol,
        DirectFailAsyncFileSystem,
    )
    monkeypatch.setattr(DirectFailAsyncFileSystem, "data", zmumu_data)
    monkeypatch.setattr(DirectFailAsyncFileSystem, "error", None)
    return f"{DirectFailAsyncFileSystem.protocol}:///test_1805/Zmumu.root"


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (DROPPED_CONNECTION, CoalescedReadError),
        (
            FileNotFoundError(errno.ENOENT, "No such file", "/some/file.root"),
            FileNotFoundError,
        ),
    ],
)
def test_chunk_converts_cat_file_errors(
    direct_fail_file, monkeypatch, original, expected
):
    with uproot.source.fsspec.FSSpecSource(direct_fail_file) as source:
        monkeypatch.setattr(DirectFailMemoryFileSystem, "cat_file_error", original)
        with pytest.raises(expected, match="bytes 0:8") as excinfo:
            source.chunk(0, 8)

    assert type(excinfo.value) is expected
    assert excinfo.value.__cause__ is original
    assert getattr(excinfo.value, "coalesced_read", False)
    assert direct_fail_file in str(excinfo.value)


def test_chunks_converts_directly_raised_cat_ranges_error(
    direct_fail_file, monkeypatch
):
    with uproot.open(direct_fail_file, handler=uproot.source.fsspec.FSSpecSource) as f:
        tree = f["events"]
        monkeypatch.setattr(
            DirectFailMemoryFileSystem, "cat_ranges_error", DROPPED_CONNECTION
        )
        with pytest.raises(CoalescedReadError, match=r"Zmumu\.root") as excinfo:
            tree.arrays(["px1", "py1"], library="np")

    assert excinfo.value.__cause__ is DROPPED_CONNECTION
    assert getattr(excinfo.value, "coalesced_read", False)
    assert direct_fail_file in str(excinfo.value)


def test_chunks_converts_directly_raised_async_cat_ranges_error(
    direct_fail_async_file, monkeypatch
):
    with uproot.open(
        direct_fail_async_file, handler=uproot.source.fsspec.FSSpecSource
    ) as f:
        tree = f["events"]
        monkeypatch.setattr(DirectFailAsyncFileSystem, "error", DROPPED_CONNECTION)
        with pytest.raises(CoalescedReadError, match=r"Zmumu\.root") as excinfo:
            tree.arrays(["px1", "py1"], library="np")

    assert excinfo.value.__cause__ is DROPPED_CONNECTION
    assert direct_fail_async_file in str(excinfo.value)


def test_chunks_converts_wasm_directly_raised_cat_ranges_error(
    direct_fail_file, monkeypatch
):
    with uproot.source.fsspec.FSSpecSource(direct_fail_file) as source:
        monkeypatch.setattr(uproot._util, "wasm", True)
        monkeypatch.setattr(
            DirectFailMemoryFileSystem, "cat_ranges_error", DROPPED_CONNECTION
        )
        (chunk,) = source.chunks([(0, 40)], queue.Queue())
        with pytest.raises(CoalescedReadError, match="bytes 0:40") as excinfo:
            chunk.wait()

        assert excinfo.value.__cause__ is DROPPED_CONNECTION
        assert direct_fail_file in str(excinfo.value)

        monkeypatch.setattr(
            DirectFailMemoryFileSystem, "cat_ranges_error", TypeError("bad argument")
        )
        with pytest.raises(TypeError, match="bad argument"):
            source.chunks([(0, 40)], queue.Queue())


@pytest.mark.parametrize(
    "error",
    [
        TypeError("bad argument"),
        AttributeError("missing attribute"),
        KeyError("missing key"),
        asyncio.CancelledError(),
        concurrent.futures.CancelledError(),
    ],
)
def test_non_io_and_cancelled_errors_not_wrapped(direct_fail_file, monkeypatch, error):
    with uproot.source.fsspec.FSSpecSource(direct_fail_file) as source:
        monkeypatch.setattr(DirectFailMemoryFileSystem, "cat_file_error", error)
        with pytest.raises(type(error)):
            source.chunk(0, 8)

        monkeypatch.setattr(DirectFailMemoryFileSystem, "cat_file_error", None)
        monkeypatch.setattr(DirectFailMemoryFileSystem, "cat_ranges_error", error)
        (chunk,) = source.chunks([(0, 40)], queue.Queue())
        expected_chunks = (
            concurrent.futures.CancelledError
            if isinstance(error, asyncio.CancelledError)
            else type(error)
        )
        with pytest.raises(expected_chunks):
            chunk.wait()


def test_slice_future_local_wait_timeout_not_wrapped():
    parent = concurrent.futures.Future()
    sliced = SliceFuture(parent, 0, "'root://host/file.root' bytes 0:8")
    with pytest.raises(TimeoutError) as excinfo:
        sliced.result(timeout=0.001)
    assert not getattr(excinfo.value, "coalesced_read", False)

    # A TimeoutError raised by the task itself (future is done) is wrapped.
    done_parent = concurrent.futures.Future()
    done_parent.set_exception(TimeoutError("remote read timed out"))
    done_sliced = SliceFuture(done_parent, 0, "'root://host/file.root' bytes 0:8")
    with pytest.raises(TimeoutError, match="bytes 0:8") as excinfo_done:
        done_sliced.result(timeout=0.001)
    assert getattr(excinfo_done.value, "coalesced_read", False)

    # uproot.source.futures.Future uses _finished instead of done().
    uproot_future = uproot.source.futures.Future(lambda: None, ())
    uproot_sliced = SliceFuture(uproot_future, 0, "'root://host/file.root' bytes 0:8")
    with pytest.raises(TimeoutError) as excinfo_uproot:
        uproot_sliced.result(timeout=0.001)
    assert not getattr(excinfo_uproot.value, "coalesced_read", False)

    def raise_timeout():
        raise TimeoutError("backend timed out")

    done_uproot_future = uproot.source.futures.Future(raise_timeout, ())
    done_uproot_future._run()
    done_uproot_sliced = SliceFuture(
        done_uproot_future, 0, "'root://host/file.root' bytes 0:8"
    )
    with pytest.raises(TimeoutError, match="bytes 0:8") as excinfo_uproot_done:
        done_uproot_sliced.result(timeout=0.001)
    assert getattr(excinfo_uproot_done.value, "coalesced_read", False)

    # Fallback for custom futures without done() or _finished.
    class BareTimeoutFuture:
        def result(self, timeout=None):
            raise TimeoutError("bare timeout")

    bare_sliced = SliceFuture(
        BareTimeoutFuture(), 0, "'root://host/file.root' bytes 0:8"
    )
    with pytest.raises(TimeoutError, match="bytes 0:8") as excinfo_bare:
        bare_sliced.result(timeout=0.001)
    assert getattr(excinfo_bare.value, "coalesced_read", False)


@pytest.mark.parametrize("open_files", [True, False])
@pytest.mark.parametrize("allowed", [True, (PayloadError,)])
def test_direct_cat_ranges_raise_in_dask_report(
    direct_fail_file, monkeypatch, allowed, open_files
):
    dask = pytest.importorskip("dask")
    pytest.importorskip("dask_awkward")
    collection, report = uproot.dask(
        {direct_fail_file: "events"},
        library="ak",
        open_files=open_files,
        allow_read_errors_with_report=allowed,
        handler=uproot.source.fsspec.FSSpecSource,
    )
    monkeypatch.setattr(
        DirectFailMemoryFileSystem, "cat_ranges_error", DROPPED_CONNECTION
    )
    _, creport = dask.compute(collection, report, scheduler="synchronous")

    assert creport[0].exception == "CoalescedReadError"
    assert direct_fail_file in creport[0].message


def test_error_preserves_host_and_sanitizes_url(zmumu_data, monkeypatch):
    monkeypatch.setitem(
        sys.modules["fsspec.registry"]._registry,
        HostStrippingFileSystem.protocol,
        HostStrippingFileSystem,
    )
    monkeypatch.setattr(HostStrippingFileSystem, "cat_file_error", None)
    monkeypatch.setattr(HostStrippingFileSystem, "cat_ranges_error", None)

    url = (
        "failinghost1805://user:secretpass@cache1.example"
        "/test_1805/Zmumu.root?sig=topsecret"
    )
    fs = HostStrippingFileSystem()
    fs.pipe_file("/test_1805/Zmumu.root", zmumu_data)
    try:
        with uproot.source.fsspec.FSSpecSource(url) as source:
            monkeypatch.setattr(
                HostStrippingFileSystem, "cat_file_error", DROPPED_CONNECTION
            )
            with pytest.raises(CoalescedReadError, match="bytes 0:8") as exc_single:
                source.chunk(0, 8)
            assert "cache1.example" in str(exc_single.value)
            assert "secretpass" not in str(exc_single.value)
            assert "topsecret" not in str(exc_single.value)

            monkeypatch.setattr(HostStrippingFileSystem, "cat_file_error", None)
            monkeypatch.setattr(
                HostStrippingFileSystem, "cat_ranges_error", DROPPED_CONNECTION
            )
            (chunk,) = source.chunks([(0, 40)], queue.Queue())
            with pytest.raises(CoalescedReadError, match="bytes 0:40") as exc_batch:
                chunk.wait()
            assert "cache1.example" in str(exc_batch.value)
            assert "secretpass" not in str(exc_batch.value)
            assert "topsecret" not in str(exc_batch.value)
    finally:
        fs.rm("/test_1805/Zmumu.root")


def test_sanitize_url_chained_and_local():
    assert (
        _sanitize_url("simplecache::https://u:p@host.example:8443/a/b.root?token=xyz")
        == "simplecache::https://host.example:8443/a/b.root"
    )
    assert _sanitize_url("/local/path/file.root") == "/local/path/file.root"
