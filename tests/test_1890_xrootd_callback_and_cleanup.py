# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""Regression tests for issue #1890: XRootD callback validation and _open cleanup."""

from __future__ import annotations

import types

import pytest

import uproot
import uproot.source.futures
from uproot.source.xrootd import XRootDResource, XRootDSource


class Status:
    def __init__(self, error=False, code=0, message="ok", su_continue=None):
        self.error = error
        self.code = code
        self.message = message
        if su_continue is not None:
            self.suContinue = su_continue


class FakeFile:
    properties = {"LastURL": "root://server//file", "DataServer": "root://server"}

    def __init__(self):
        self.closed = 0

    def open(self, path, timeout):
        return Status(), None

    def close(self, timeout):
        self.closed += 1

    def get_property(self, name):
        return self.properties[name]


class FakeURL:
    def __init__(self, url):
        self.protocol, _, rest = url.partition("://")
        self.hostid = rest.partition("/")[0]


@pytest.fixture
def fake_client(monkeypatch):
    class FileSystem:
        result = (Status(), b"1024\n2097136\n")

        def __init__(self, url):
            self.url = url

        def query(self, code, arg):
            return FileSystem.result

    client = types.SimpleNamespace(
        File=FakeFile,
        URL=FakeURL,
        FileSystem=FileSystem,
        flags=types.SimpleNamespace(
            QueryCode=types.SimpleNamespace(CONFIG="config"),
        ),
    )
    monkeypatch.setattr(uproot.extras, "XRootD_client", lambda: client)
    return client


@pytest.mark.parametrize(
    ("response", "expected_message"),
    [
        (None, "incomplete XRootD vector response"),
        (
            types.SimpleNamespace(
                chunks=[types.SimpleNamespace(offset=0, length=4, buffer=b"ab")]
            ),
            "malformed XRootD vector response",
        ),
        (
            types.SimpleNamespace(
                chunks=[types.SimpleNamespace(offset=100, length=4, buffer=b"abcd")]
            ),
            "malformed XRootD vector response",
        ),
        (
            types.SimpleNamespace(
                chunks=[types.SimpleNamespace(offset=0, length=4, buffer=b"abcd")]
            ),
            "incomplete XRootD vector response",
        ),
        (
            types.SimpleNamespace(
                chunks=[
                    types.SimpleNamespace(offset=0, length=4, buffer=b"abcd"),
                    types.SimpleNamespace(offset=4, length=4, buffer=b"ef"),
                ]
            ),
            "malformed XRootD vector response",
        ),
    ],
)
def test_callback_rejects_malformed_or_incomplete_response(
    fake_client, response, expected_message
):
    resource = XRootDResource("f.root", 5)
    results = {}
    futures = {
        (0, 4): XRootDResource.partfuture(results, 0, 4),
        (4, 8): XRootDResource.partfuture(results, 4, 8),
    }

    resource.callbacker(futures, results)(Status(), response, None)

    for future in futures.values():
        with pytest.raises(OSError, match=expected_message):
            future.result(timeout=0)


def test_callback_waits_for_continuation_before_running_futures(fake_client):
    resource = XRootDResource("f.root", 5)
    results = {}
    futures = {
        (0, 4): XRootDResource.partfuture(results, 0, 4),
        (4, 8): XRootDResource.partfuture(results, 4, 8),
    }
    callback = resource.callbacker(futures, results)

    callback(
        Status(error=False, code=1, su_continue=1),
        types.SimpleNamespace(
            chunks=[types.SimpleNamespace(offset=0, length=4, buffer=b"abcd")]
        ),
        None,
    )
    assert not futures[0, 4]._finished.is_set()
    assert not futures[4, 8]._finished.is_set()

    callback(
        Status(error=False, code=0, su_continue=1),
        types.SimpleNamespace(
            chunks=[types.SimpleNamespace(offset=4, length=4, buffer=b"efgh")]
        ),
        None,
    )
    assert futures[0, 4].result(timeout=0) == b"abcd"
    assert futures[4, 8].result(timeout=0) == b"efgh"


@pytest.mark.parametrize("use_threads", [True, False])
def test_open_cleans_up_resource_and_executor_when_config_fails(
    fake_client, monkeypatch, use_threads
):
    opened_files = []

    class TrackedFile(FakeFile):
        def __init__(self):
            super().__init__()
            opened_files.append(self)

    shutdowns = []
    orig_pool = uproot.source.futures.ResourceThreadPoolExecutor
    orig_trivial = uproot.source.futures.ResourceTrivialExecutor

    class TrackedPool(orig_pool):
        def shutdown(self, wait=True):
            shutdowns.append("pool")
            return super().shutdown(wait=wait)

    class TrackedTrivial(orig_trivial):
        def shutdown(self):
            shutdowns.append("trivial")
            return super().shutdown()

    monkeypatch.setattr(fake_client, "File", TrackedFile)
    monkeypatch.setattr(
        uproot.source.futures, "ResourceThreadPoolExecutor", TrackedPool
    )
    monkeypatch.setattr(
        uproot.source.futures, "ResourceTrivialExecutor", TrackedTrivial
    )
    fake_client.FileSystem.result = (
        Status(error=True, code=206, message="operation timed out"),
        None,
    )

    with pytest.raises(TimeoutError, match="operation timed out"):
        XRootDSource("f.root", timeout=5, use_threads=use_threads, num_workers=1)

    assert len(opened_files) == 1
    assert opened_files[0].closed == 1
    assert shutdowns == ["pool" if use_threads else "trivial"]
