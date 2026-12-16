# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import io

import numpy as np
import pytest

import uproot


@pytest.mark.parametrize("bad_bytes", [-1, 0, 1, 3, True, False, 4.5, "4"])
def test_initial_directory_bytes_validation_root(tmp_path, bad_bytes):
    path = tmp_path / "bad_root.root"
    with pytest.raises(ValueError, match="initial_directory_bytes"):
        uproot.recreate(path, initial_directory_bytes=bad_bytes)
    assert not path.exists()

    with pytest.raises(ValueError, match="initial_directory_bytes"):
        uproot.create(path, initial_directory_bytes=bad_bytes)
    assert not path.exists()


@pytest.mark.parametrize("bad_bytes", [-1, 0, 1, 3])
def test_initial_directory_bytes_validation_nested_and_update(tmp_path, bad_bytes):
    path = tmp_path / "good_root.root"
    with uproot.recreate(path, initial_directory_bytes=4) as f:
        with pytest.raises(ValueError, match="initial_directory_bytes"):
            f.mkdir("sub", initial_directory_bytes=bad_bytes)
        with pytest.raises(ValueError, match="initial_directory_bytes"):
            f.file.initial_directory_bytes = bad_bytes
        sub = f.mkdir("sub", initial_directory_bytes=4)
        sub["t"] = {"x": np.array([1, 2, 3], dtype=np.int64)}

    with pytest.raises(ValueError, match="initial_directory_bytes"):
        uproot.update(path, initial_directory_bytes=bad_bytes)

    with uproot.open(path) as f:
        assert f["sub/t"]["x"].array().tolist() == [1, 2, 3]


def test_directory_data_serialization_overflow_guard(tmp_path):
    path = tmp_path / "overflow.root"
    with uproot.recreate(path, initial_directory_bytes=4) as f:
        dir_data = f._cascading._data
        # Simulate a serialization larger than the directory's allocation
        dir_data._allocation = 3
        dir_data._file_dirty = True
        with pytest.raises(ValueError, match="exceeds allocation"):
            dir_data.write(f._file.sink)
        # Restore valid allocation so context manager closes cleanly
        dir_data._allocation = 4
        dir_data._file_dirty = False


class _PartialWriteBytesIO(io.BytesIO):
    """File-like object whose write() accepts at most `max_chunk` bytes per call."""

    def __init__(self, max_chunk: int):
        super().__init__()
        self.max_chunk = max_chunk
        self.write_calls = 0

    def write(self, b):
        self.write_calls += 1
        view = memoryview(b).cast("B")
        return super().write(view[: self.max_chunk])


class _ZeroWriteBytesIO(io.BytesIO):
    """File-like object whose write() makes zero progress."""

    def write(self, b):
        return 0


class _NoneReturningBytesIO(io.BytesIO):
    """File-like object whose write() writes all bytes and returns None."""

    def write(self, b):
        super().write(b)


def test_file_sink_partial_write_completes_all_bytes():
    buf = _PartialWriteBytesIO(max_chunk=3)
    sink = uproot.sink.file.FileSink(buf)
    payload = b"0123456789"
    written = sink.write(0, payload)
    assert written == len(payload)
    assert buf.write_calls == 4
    assert buf.getvalue() == payload

    sink.set_file_length(15)
    assert buf.getvalue() == payload + b"\x00" * 5


def test_file_sink_zero_progress_write_raises():
    buf = _ZeroWriteBytesIO()
    sink = uproot.sink.file.FileSink(buf)
    with pytest.raises(OSError, match="could not write"):
        sink.write(0, b"hello")


def test_file_sink_none_returning_write_completes():
    buf = _NoneReturningBytesIO()
    with uproot.recreate(buf) as f:
        f["x"] = "hello"
        raw = buf.getvalue()

    with uproot.open(io.BytesIO(raw)) as f:
        assert f["x"] == "hello"


def test_recreate_with_partial_writing_stream_roundtrip():
    buf = _PartialWriteBytesIO(max_chunk=7)
    with uproot.recreate(buf) as f:
        f["tree"] = {"a": np.arange(5, dtype=np.int32)}
        raw = buf.getvalue()

    with uproot.open(io.BytesIO(raw)) as f:
        assert f["tree"]["a"].array().tolist() == [0, 1, 2, 3, 4]
