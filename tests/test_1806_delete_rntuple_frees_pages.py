# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import io

import numpy as np
import pytest

import uproot
import uproot.writing._cascade as casc
import uproot.writing.writable as writable

ak = pytest.importorskip("awkward")


def _is_free(writable_file, start, stop):
    return any(
        fs <= start and stop <= fe
        for fs, fe in writable_file._file._cascading.freesegments._data.slices
    )


def _blob_key_ranges(directory, name):
    key = directory._cascading.data.get_key(name, None)
    ntuple = directory._file._read_key(key, directory)
    sink = directory._file.sink
    specs = writable._collect_rntuple_blob_ranges(ntuple)
    ranges = []
    for start, stop in specs:
        key_range = writable._resolve_rblob_key_range(sink, start, stop - start)
        if key_range is not None:
            ranges.append(key_range)
    anchor_range = (
        key.seek_location,
        key.seek_location + key.num_bytes + key.compressed_bytes,
    )
    return anchor_range, ranges


def _make_rblob(f_nbytes, f_version, f_keylen, f_seek_key, suffix=b"\x05RBlob\x00\x00"):
    fmt = (
        uproot.reading._key_format_big
        if f_version > 1000
        else uproot.reading._key_format_small
    )
    header = fmt.pack(f_nbytes, f_version, 0, 0, f_keylen, 0, f_seek_key, 100)
    return header + suffix


class _Obj:
    def __init__(self, **members):
        self._members = members

    def has_member(self, name):
        return name in self._members

    def member(self, name):
        val = self._members[name]
        if isinstance(val, BaseException):
            raise val
        return val

    def __getattr__(self, name):
        if name in self._members:
            val = self._members[name]
            if isinstance(val, BaseException):
                raise val
            return val
        raise AttributeError(name)


class _Sink:
    def __init__(self, data):
        self._data = data

    def read(self, seek, length, insist=False):
        if isinstance(self._data, BaseException):
            raise self._data
        return self._data[seek : seek + length]


def test_repeated_create_and_delete_rntuple_stabilizes_file_size(tmp_path):
    filename = tmp_path / "rntuple_reuse.root"
    with uproot.recreate(filename) as f:
        f["keep"] = {"a": np.arange(10, dtype=np.int64)}
        keep_nt = f.mkrntuple("keep_nt", {"k": "int64"})
        keep_nt.extend({"k": np.arange(50, dtype=np.int64)})

    sizes = []
    for i in range(6):
        with uproot.update(filename) as f:
            nt = f.mkrntuple("tmp_nt", {"x": "int64", "y": "var * float64"})
            nt.extend(
                {
                    "x": np.arange(2000, dtype=np.int64) + i,
                    "y": ak.Array([[float(j)] * (j % 4 + 1) for j in range(2000)]),
                }
            )
            nt.extend(
                {
                    "x": np.arange(2000, dtype=np.int64),
                    "y": ak.Array([[float(j)] * (j % 3 + 1) for j in range(2000)]),
                }
            )
        with uproot.update(filename) as f:
            del f["tmp_nt"]
            assert "tmp_nt" not in f
        sizes.append(filename.stat().st_size)

    assert sizes[-1] - sizes[0] < 1024

    with uproot.open(filename) as f:
        assert sorted(f.keys(cycle=False)) == ["keep", "keep_nt"]
        assert f["keep_nt"].arrays().k.to_list() == list(range(50))


def test_delete_rntuple_same_session_and_bytesio():
    class _KeepOpenBytesIO(io.BytesIO):
        def close(self):
            self.seek(0)

    buf = _KeepOpenBytesIO()
    with uproot.recreate(buf) as f:
        keep_nt = f.mkrntuple("keep_nt", {"k": "int64"})
        keep_nt.extend({"k": np.array([1, 2, 3], dtype=np.int64)})

        tmp_nt = f.mkrntuple("sub/tmp_nt", {"x": "int64"})
        tmp_nt.extend({"x": np.arange(100, dtype=np.int64)})

        sub = f["sub"]
        anchor_range, blob_ranges = _blob_key_ranges(sub, "tmp_nt")
        assert len(blob_ranges) >= 4
        assert not _is_free(f, *anchor_range)
        assert not any(_is_free(f, *r) for r in blob_ranges)

        del f["sub/tmp_nt"]
        assert _is_free(f, *anchor_range)
        assert all(_is_free(f, *r) for r in blob_ranges)
        with pytest.raises(ValueError, match="deleted"):
            tmp_nt.extend({"x": np.array([4], dtype=np.int64)})

    with uproot.open(buf) as f:
        assert "sub/tmp_nt" not in f
        assert f["keep_nt"].arrays().k.to_list() == [1, 2, 3]


@pytest.mark.parametrize("compression", [None, uproot.ZLIB(4)], ids=["none", "zlib"])
def test_delete_empty_and_extended_rntuple_compressed(tmp_path, compression):
    filename = tmp_path / "rntuple_comp.root"
    with uproot.recreate(filename, compression=compression) as f:
        keep_nt = f.mkrntuple("keep_nt", {"k": "int32"})
        keep_nt.extend({"k": np.arange(10, dtype=np.int32)})

        empty_nt = f.mkrntuple("empty_nt", {"e": "int64"})
        assert empty_nt.num_entries == 0

        full_nt = f.mkrntuple("full_nt", {"a": "int64", "b": "var * float64"})
        full_nt.extend(
            {
                "a": np.arange(30, dtype=np.int64),
                "b": ak.Array([[float(i), float(i + 1)] for i in range(30)]),
            }
        )

    with uproot.update(filename) as f:
        f["full_nt"].add_fields({"c": np.float32})
        f["full_nt"].extend(
            {
                "a": np.arange(10, dtype=np.int64),
                "b": ak.Array([[1.5] for _ in range(10)]),
                "c": np.arange(10, dtype=np.float32),
            }
        )

    with uproot.update(filename) as f:
        empty_anchor, empty_blobs = _blob_key_ranges(f, "empty_nt")
        full_anchor, full_blobs = _blob_key_ranges(f, "full_nt")
        assert len(empty_blobs) == 2
        assert len(full_blobs) >= 6

        del f["empty_nt"]
        assert _is_free(f, *empty_anchor)
        assert all(_is_free(f, *r) for r in empty_blobs)

        del f["full_nt"]
        assert _is_free(f, *full_anchor)
        assert all(_is_free(f, *r) for r in full_blobs)

    with uproot.open(filename) as f:
        assert f.keys(cycle=False) == ["keep_nt"]
        assert f["keep_nt"].arrays().k.to_list() == list(range(10))


@pytest.mark.parametrize("shared", ["cycle", "alias"])
def test_shared_rntuple_key_keeps_blobs_until_last_reference(tmp_path, shared):
    filename = tmp_path / "shared_rntuple.root"
    with uproot.recreate(filename) as f:
        nt = f.mkrntuple("nt", {"x": "int64"})
        nt.extend({"x": np.array([10, 20, 30], dtype=np.int64)})
        key = f._cascading.data.get_key("nt", None)
        if shared == "cycle":
            alias = casc.Key(
                key.location,
                key.uncompressed_bytes,
                key.compressed_bytes,
                casc.String(None, key.classname.string),
                casc.String(None, "nt"),
                casc.String(None, key.title.string),
                2,
                key.parent_location,
                key.seek_location,
                big=key.big,
            )
            f._cascading._data.add_key(alias)
            first, second = "nt;1", "nt;2"
        else:
            f.mkdir("sub")
            sub = f["sub"]
            alias = casc.Key(
                key.location,
                key.uncompressed_bytes,
                key.compressed_bytes,
                casc.String(None, key.classname.string),
                casc.String(None, "a2"),
                casc.String(None, key.title.string),
                1,
                sub._cascading.header.begin_location,
                key.seek_location,
                big=key.big,
            )
            sub._cascading._data.add_key(alias)
            sub._cascading.write(f._file.sink)
            first, second = "nt", "sub/a2"
        f._cascading.write(f._file.sink)

    with uproot.update(filename) as f:
        target_dir = f["sub"] if shared == "alias" else f
        second_name = second.split("/")[-1].split(";")[0]
        anchor_range, blob_ranges = _blob_key_ranges(target_dir, second_name)

        del f[first]
        assert not _is_free(f, *anchor_range)
        assert not any(_is_free(f, *r) for r in blob_ranges)

    with uproot.open(filename) as f:
        assert f[second].arrays().x.to_list() == [10, 20, 30]

    with uproot.update(filename) as f:
        del f[second]
        assert _is_free(f, *anchor_range)
        assert all(_is_free(f, *r) for r in blob_ranges)


def test_shared_blobs_across_anchors_and_multipage_rblob_untouched(
    tmp_path, monkeypatch
):
    filename = tmp_path / "shared_blobs.root"
    with uproot.recreate(filename) as f:
        nt1 = f.mkrntuple("nt1", {"x": "int64"})
        nt1.extend({"x": np.arange(20, dtype=np.int64)})
        nt2 = f.mkrntuple("nt2", {"x": "int64"})
        nt2.extend({"x": np.arange(20, 40, dtype=np.int64)})

    with uproot.update(filename) as f:
        anchor1, blobs1 = _blob_key_ranges(f, "nt1")
        anchor2, blobs2 = _blob_key_ranges(f, "nt2")
        k1 = f._cascading.data.get_key("nt1", None)
        r1 = f._file._read_key(k1, f)
        r2 = f._file._read_key(f._cascading.data.get_key("nt2", None), f)
        shared_seek = r2.footer.cluster_group_records[0].page_list_link.locator.offset
        shared_nbytes = r2.footer.cluster_group_records[
            0
        ].page_list_link.locator.num_bytes
        shared_key_range = writable._resolve_rblob_key_range(
            f._file.sink, shared_seek, shared_nbytes
        )
        assert shared_key_range is not None

        # Simulate a surviving anchor referencing one of nt1's blob seeks directly,
        # plus an enclosing multi-page RBlob container wrapping two consecutive payloads.
        orig_collect = writable._collect_rntuple_blob_ranges

        # Pick nt1's data page range and wrap both a synthetic multi-page key around
        # a separate blob AND mark nt2 as sharing nt1's header seek.
        nt1_header_range = writable._resolve_rblob_key_range(
            f._file.sink, int(r1.member("fSeekHeader")), int(r1.member("fNBytesHeader"))
        )
        assert nt1_header_range is not None

        multi_payload = b"AAAA" + b"BBBB"
        multi_start = f._file._cascading.freesegments.allocate(42 + len(multi_payload))
        multi_header = _make_rblob(42 + len(multi_payload), 1004, 42, multi_start)
        f._file.sink.write(multi_start, multi_header + multi_payload)
        f._file.sink.flush()

        def patched_collect(ntuple):
            specs = orig_collect(ntuple)
            if int(ntuple.member("fSeekHeader")) == int(r1.member("fSeekHeader")):
                specs = [*specs, (multi_start + 42, multi_start + 42 + 4)]
            elif int(ntuple.member("fSeekHeader")) == int(r2.member("fSeekHeader")):
                specs = [
                    *specs,
                    (
                        int(r1.member("fSeekHeader")),
                        int(r1.member("fSeekHeader")) + int(r1.member("fNBytesHeader")),
                    ),
                ]
            return specs

        monkeypatch.setattr(writable, "_collect_rntuple_blob_ranges", patched_collect)
        del f["nt1"]
        monkeypatch.undo()

        assert _is_free(f, *anchor1)
        assert not _is_free(f, *anchor2)
        assert not _is_free(f, *nt1_header_range)
        assert not _is_free(f, multi_start, multi_start + 42 + len(multi_payload))
        assert not _is_free(f, *shared_key_range)
        assert not any(_is_free(f, *r) for r in blobs2)
        for r in blobs1:
            if r != nt1_header_range:
                assert _is_free(f, *r)

    with uproot.open(filename) as f:
        assert f["nt2"].arrays().x.to_list() == list(range(20, 40))


def test_resolve_rblob_key_range():
    resolve = writable._resolve_rblob_key_range

    # Big RBlob (42-byte header) at offset 100 with 20-byte payload
    buf = bytearray(256)
    buf[100:142] = _make_rblob(62, 1004, 42, 100)
    assert resolve(_Sink(bytes(buf)), 142, 20) == (100, 162)

    # Small RBlob (34-byte header) at offset 60 with 15-byte payload
    buf[60:94] = _make_rblob(49, 4, 34, 60)
    assert resolve(_Sink(bytes(buf)), 94, 15) == (60, 109)

    # Multi-page RBlob (fNbytes != keylen + payload_nbytes) is refused
    assert resolve(_Sink(bytes(buf)), 142, 10) is None

    # Wrong version / fKeylen / fSeekKey / suffix / negative version rejected
    bad = bytearray(buf)
    bad[100:142] = _make_rblob(62, -1, 42, 100)
    assert resolve(_Sink(bytes(bad)), 142, 20) is None
    bad[100:142] = _make_rblob(62, 1004, 42, 100, suffix=b"\x05Other\x00\x00")
    assert resolve(_Sink(bytes(bad)), 142, 20) is None

    # Non-positive key_seek (payload seek <= 34) skips both formats cleanly
    assert resolve(_Sink(bytes(buf)), 30, 20) is None

    # Truncated read and I/O failure both return None cleanly
    assert resolve(_Sink(bytes(buf[:120])), 142, 20) is None
    assert resolve(_Sink(OSError("io error")), 142, 20) is None


def test_collect_rntuple_blob_ranges_variants():
    standard = uproot.const.RNTupleLocatorType.STANDARD
    large = uproot.const.RNTupleLocatorType.LARGE
    page_list = _Obj(
        pagelinklist=[
            [
                _Obj(
                    pages=[
                        _Obj(locator=_Obj(type=standard, offset=500, num_bytes=40)),
                        _Obj(locator=_Obj(type=standard, offset=500, num_bytes=40)),
                        _Obj(locator=_Obj(type=large, offset=600, num_bytes=50)),
                        _Obj(locator=_Obj(type=standard, offset=0, num_bytes=10)),
                        _Obj(locator=_Obj(type=standard, offset=700, num_bytes=0)),
                        _Obj(locator=_Obj(type=99, offset=800, num_bytes=10)),
                    ]
                )
            ]
        ]
    )
    nt = _Obj(
        fSeekHeader=100,
        fNBytesHeader=20,
        fSeekFooter=0,
        fNBytesFooter=30,
        footer=_Obj(
            cluster_group_records=[
                _Obj(
                    page_list_link=_Obj(
                        locator=_Obj(type=standard, offset=300, num_bytes=25)
                    )
                ),
                _Obj(
                    page_list_link=_Obj(
                        locator=_Obj(type=standard, offset=0, num_bytes=25)
                    )
                ),
            ]
        ),
        page_list_envelopes=[page_list],
    )
    assert writable._collect_rntuple_blob_ranges(nt) == [
        (100, 120),
        (300, 325),
        (500, 540),
        (600, 650),
    ]

    empty_anchor = _Obj(
        fSeekHeader=0,
        fNBytesHeader=0,
        fSeekFooter=200,
        fNBytesFooter=0,
        footer=_Obj(cluster_group_records=[]),
        page_list_envelopes=[],
    )
    assert writable._collect_rntuple_blob_ranges(empty_anchor) == []


def _fail_read(target_name):
    def inject(monkeypatch, f):
        orig = f._file._read_key

        def read_key(key, parent=None, minimal_ttree_metadata=False):
            if key.name.string == target_name:
                raise OSError("corrupt rntuple")
            return orig(key, parent, minimal_ttree_metadata=minimal_ttree_metadata)

        monkeypatch.setattr(f._file, "_read_key", read_key)

    return inject


def _fail_collect(monkeypatch, f):
    def collect(ntuple):
        raise RuntimeError("broken rntuple metadata")

    monkeypatch.setattr(writable, "_collect_rntuple_blob_ranges", collect)


def _fail_subdir(monkeypatch, f):
    def subdir(self, key):
        raise OSError("broken subdir")

    monkeypatch.setattr(writable.WritableDirectory, "_subdir", subdir)


@pytest.mark.parametrize(
    "inject",
    [_fail_read("nt1"), _fail_collect, _fail_read("nt2"), _fail_subdir],
    ids=[
        "deleted-rntuple-unreadable",
        "collect-fails",
        "other-rntuple-unreadable",
        "subdir",
    ],
)
def test_delete_rntuple_fails_closed(tmp_path, monkeypatch, inject):
    filename = tmp_path / "fail_closed_rntuple.root"
    with uproot.recreate(filename) as f:
        f.mkrntuple("nt1", {"x": "int64"}).extend({"x": np.arange(10, dtype=np.int64)})
        f.mkrntuple("nt2", {"y": "int64"}).extend({"y": np.arange(10, dtype=np.int64)})
        f["sub/nested"] = {"z": np.array([1, 2], dtype=np.int64)}

    with uproot.update(filename) as f:
        _, blobs = _blob_key_ranges(f, "nt1")
        inject(monkeypatch, f)
        del f["nt1"]
        monkeypatch.undo()
        assert "nt1" not in f
        assert not any(_is_free(f, *r) for r in blobs)
        assert f._file._rntuple_blob_seeks_cache is None

    with uproot.open(filename) as f:
        assert f["nt2"].arrays().y.to_list() == list(range(10))


def test_delete_rntuple_empty_candidates_keeps_cache_none(tmp_path, monkeypatch):
    filename = tmp_path / "empty_candidates.root"
    with uproot.recreate(filename) as f:
        f.mkrntuple("nt1", {"x": "int64"})

    with uproot.update(filename) as f:
        anchor_range, blobs = _blob_key_ranges(f, "nt1")
        monkeypatch.setattr(writable, "_collect_rntuple_blob_ranges", lambda _: [])
        del f["nt1"]
        assert f._file._rntuple_blob_seeks_cache is None
        assert _is_free(f, *anchor_range)
        assert not any(_is_free(f, *r) for r in blobs)


def test_rntuple_blob_seeks_cache_lifecycle(tmp_path):
    filename = tmp_path / "cache_rntuple.root"
    with uproot.recreate(filename) as f:
        f.mkrntuple("nt1", {"x": "int64"}).extend({"x": np.array([1], dtype=np.int64)})
        f.mkrntuple("nt2", {"x": "int64"}).extend({"x": np.array([2], dtype=np.int64)})
        f.mkrntuple("nt3", {"x": "int64"}).extend({"x": np.array([3], dtype=np.int64)})

    with uproot.update(filename) as f:
        assert f._file._rntuple_blob_seeks_cache is None

        del f["nt1"]
        cache = f._file._rntuple_blob_seeks_cache
        assert {name for _, name, _, _ in cache} == {"nt2", "nt3"}

        # Cache reused on next delete without re-scanning all keys
        anchor2, blobs2 = _blob_key_ranges(f, "nt2")
        del f["nt2"]
        assert _is_free(f, *anchor2)
        assert all(_is_free(f, *r) for r in blobs2)
        assert {name for _, name, _, _ in f._file._rntuple_blob_seeks_cache} == {"nt3"}

        # mkrntuple invalidates cache
        f.mkrntuple("nt4", {"x": "int64"}).extend({"x": np.array([4], dtype=np.int64)})
        assert f._file._rntuple_blob_seeks_cache is None

        # extend invalidates cache
        f._file._rntuple_blob_seeks_cache = {}
        f["nt4"].extend({"x": np.array([5], dtype=np.int64)})
        assert f._file._rntuple_blob_seeks_cache is None

        # add_fields invalidates cache
        f._file._rntuple_blob_seeks_cache = {}
        f["nt4"].add_fields({"w": np.float64})
        assert f._file._rntuple_blob_seeks_cache is None

        # update invalidates cache
        f._file._rntuple_blob_seeks_cache = {}
        f.update({"nt5": {"q": np.array([6], dtype=np.int64)}})
        assert f._file._rntuple_blob_seeks_cache is None
