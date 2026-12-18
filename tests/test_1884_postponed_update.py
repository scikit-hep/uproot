# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""Tests for issue #1884, phase 1: postponed bookkeeping in WritableDirectory.update.

``update`` writes each object as it comes, but writes the directories, the
TStreamerInfo, the FreeSegments and the file header once at the end of the call.
The files it writes must read back like the ones written by assigning the same
objects one at a time, and a Python exception partway must leave a valid file.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

import uproot
import uproot.sink.file
import uproot.writing._cascade
from uproot.writing.identify import to_TObjString, to_writable


def histogram(seed):
    rng = np.random.default_rng(seed)
    return np.histogram(rng.normal(size=100), bins=np.linspace(-3, 3, 13))


def objects(keys):
    return {key: histogram(i) for i, key in enumerate(keys)}


def contents(path):
    """Everything that a reader sees: keys, classnames, contents and streamers."""
    out = {}
    with uproot.open(path) as file:
        for key, classname in file.classnames(cycle=True).items():
            obj = file[key]
            if classname.startswith("TH1"):
                out[key] = (
                    classname,
                    obj.values(flow=True).tolist(),
                    obj.variances(flow=True).tolist(),
                    obj.member("fEntries"),
                )
            elif classname == "TObjString":
                out[key] = (classname, str(obj))
            elif classname == "ROOT::RNTuple":
                out[key] = (classname, obj.arrays(library="np")["x"].tolist())
            else:
                out[key] = (classname,)
        streamers = {
            (name, version)
            for name, versions in file.file.streamers.items()
            for version in versions
        }
    return out, streamers


def write_loop(path, items):
    with uproot.recreate(path) as file:
        for key, value in items.items():
            file[key] = value


def write_update(path, items):
    with uproot.recreate(path) as file:
        file.update(items)


FLAT = ["a", "b", "c", "d"]
NESTED = ["a", "x/b", "x/c", "x/y/d", "x/y/e", "z/f", "x/g"]


@pytest.mark.parametrize("keys", [FLAT, NESTED], ids=["flat", "nested"])
def test_update_equals_loop(tmp_path, keys):
    items = objects(keys)
    write_loop(tmp_path / "loop.root", items)
    write_update(tmp_path / "update.root", items)
    assert contents(tmp_path / "update.root") == contents(tmp_path / "loop.root")


def test_update_equals_loop_in_existing_directories(tmp_path):
    first = objects(["a", "x/b", "x/y/c"])
    second = objects(["d", "x/e", "x/y/f", "x/new/g", "x/y/c"])

    for name, write in [("loop", write_loop), ("update", write_update)]:
        path = tmp_path / f"{name}.root"
        write(path, first)
        with uproot.update(path) as file:
            if name == "loop":
                for key, value in second.items():
                    file[key] = value
            else:
                file.update(second)

    update, update_streamers = contents(tmp_path / "update.root")
    assert (update, update_streamers) == contents(tmp_path / "loop.root")
    assert "x/y/c;2" in update


def test_update_in_a_subdirectory_handle(tmp_path):
    path = tmp_path / "out.root"
    with uproot.recreate(path) as file:
        directory = file.mkdir("top")
        directory.update(objects(["a", "b", "sub/c", "sub/d"]))
        assert directory["sub"] is directory["sub"]
    keys, _ = contents(path)
    assert sorted(keys) == sorted(
        ["top;1", "top/a;1", "top/b;1", "top/sub;1", "top/sub/c;1", "top/sub/d;1"]
    )


def test_keyword_pairs(tmp_path):
    items = objects(["a", "b", "x/c"])
    write_loop(tmp_path / "loop.root", items)
    with uproot.recreate(tmp_path / "keywords.root") as file:
        file.update({"x/c": items["x/c"]}, a=items["a"], b=items["b"])
    with uproot.recreate(tmp_path / "only_keywords.root") as file:
        file.update(a=items["a"], b=items["b"])
        file["x/c"] = items["x/c"]

    expected = contents(tmp_path / "loop.root")
    assert contents(tmp_path / "keywords.root")[0].keys() == expected[0].keys()
    assert contents(tmp_path / "only_keywords.root") == expected


def test_directories_are_sized_up_front(tmp_path):
    keys = [f"dir{i}/hist{j}" for i in range(20) for j in range(30)]
    path = tmp_path / "out.root"
    with uproot.recreate(path, initial_directory_bytes=64) as file:
        before = file.file._cascading.freesegments.data.slices
        file.update(objects(keys))
        # only the root directory's list of keys moved, once; the new
        # directories were created at their final size
        after = file.file._cascading.freesegments.data.slices
        assert len(after) <= len(before) + 1
    with uproot.recreate(tmp_path / "loop.root", initial_directory_bytes=64) as file:
        for key, value in objects(keys).items():
            file[key] = value
        assert len(file.file._cascading.freesegments.data.slices) > 20
    keys_read, _ = contents(path)
    assert len(keys_read) == 20 * 30 + 20
    assert contents(path) == contents(tmp_path / "loop.root")


def test_root_directory_grows_several_times(tmp_path):
    keys = [f"hist{i:03d}" for i in range(200)]
    items = objects(keys)
    path = tmp_path / "out.root"
    with uproot.recreate(path, initial_directory_bytes=64) as file:
        directory = file._cascading
        locations = set()

        def pairs():
            for key, value in items.items():
                locations.add(directory.datakey.location)
                yield key, value

        file.update(pairs())
        # a generator isn't sized up front, so the list of keys moved many times
        assert len(locations) > 5

    write_loop(tmp_path / "loop.root", items)
    assert contents(path) == contents(tmp_path / "loop.root")

    # the file can be extended after reopening
    with uproot.update(path) as file:
        file.update(objects(["more1", "more2"]))
    assert len(contents(path)[0]) == 202


def test_existing_root_directory_grows_once(tmp_path):
    path = tmp_path / "out.root"
    with uproot.recreate(path, initial_directory_bytes=64) as file:
        file["first"] = histogram(0)
    with uproot.update(path) as file:
        before = file.file._cascading.freesegments.data.slices
        file.update(objects([f"hist{i}" for i in range(50)]))
        # at most one move of the root directory's list of keys
        assert len(file.file._cascading.freesegments.data.slices) <= len(before) + 1
    assert len(contents(path)[0]) == 51


def test_allocation_from_free_slices(tmp_path):
    path = tmp_path / "out.root"
    with uproot.recreate(path) as file:
        file.update(objects(["a", "b", "c", "d"]))
        del file["b"]
        del file["c"]
        free = file.file._cascading.freesegments.data.slices
        file.update({"e": histogram(10), "f": histogram(11)})
        for name in ("e", "f"):
            location = file._cascading.data.get_key(name).seek_location
            assert any(start <= location < stop for start, stop in free)

    keys, _ = contents(path)
    assert sorted(keys) == ["a;1", "d;1", "e;1", "f;1"]
    with uproot.open(path) as file:
        assert file["e"].values().tolist() == histogram(10)[0].tolist()
        assert file["f"].values().tolist() == histogram(11)[0].tolist()


def test_generator_is_consumed_lazily(tmp_path):
    items = objects(NESTED)
    path = tmp_path / "generator.root"
    seen = []
    with uproot.recreate(path) as file:

        def pairs():
            for key, value in items.items():
                # every earlier object is already in the file's directories
                seen.append(
                    sum(len(d._cascading.data.key_names) for d in all_dirs(file))
                )
                yield key, value

        file.update(pairs())

    write_update(tmp_path / "mapping.root", items)
    assert contents(path) == contents(tmp_path / "mapping.root")
    # each step adds the object and any new directories
    assert seen == sorted(seen)
    assert seen[0] == 0
    assert seen[-1] > 0


def all_dirs(file):
    out = [file]
    for directory in out:
        for key in directory._cascading.data.dir_names:
            out.append(directory[key])
    return out


def test_failure_after_creating_a_directory(tmp_path):
    path = tmp_path / "out.root"
    with uproot.recreate(path) as file:
        file["before"] = histogram(0)
        with pytest.raises(TypeError):
            file.update({"new/hist": object()})
    with uproot.open(path) as file:
        assert file.classnames() == {"before;1": "TH1D", "new;1": "TDirectory"}
        assert file["new"].keys() == []


@pytest.mark.parametrize("as_generator", [False, True])
def test_failure_partway(tmp_path, as_generator):
    path = tmp_path / "out.root"
    items = {
        "a": histogram(0),
        "x/b": "some text",
        "x/c": histogram(2),
        "x/y/bad": object(),
        "z": histogram(4),
    }
    with uproot.recreate(path) as file:
        with pytest.raises(TypeError):
            file.update(iter(items.items()) if as_generator else items)

    keys, streamers = contents(path)
    assert sorted(keys) == ["a;1", "x/b;1", "x/c;1", "x/y;1", "x;1"]
    assert keys["x/b;1"] == ("TObjString", "some text")
    assert {"TH1D", "TObjString"} <= {name for name, _ in streamers}

    # the file can be extended after the failure
    with uproot.update(path) as file:
        file["x/y/good"] = histogram(5)
    assert "x/y/good;1" in contents(path)[0]


def test_failure_when_writing_a_payload(tmp_path):
    class FailingSink(uproot.sink.file.FileSink):
        fail_at = None

        def write(self, location, serialization):
            if self.fail_at is not None and len(serialization) == self.fail_at:
                self.fail_at = None
                raise OSError("disk full")
            return super().write(location, serialization)

    class Buffer(io.BytesIO):
        def close(self):
            pass

    buffer = Buffer()
    with uproot.recreate(buffer) as file:
        file["a"] = histogram(0)
        sink = file.file.sink
        sink.__class__ = FailingSink
        payload = uproot.compression.compress(
            to_writable(histogram(1)).serialize(name="b"), file.file.compression
        )
        sink.fail_at = len(payload)
        with pytest.raises(OSError, match="disk full"):
            file.update({"b": histogram(1), "c": histogram(2)})
        # the failed object did not get a key
        assert file.keys() == ["a;1"]

    with uproot.open(io.BytesIO(buffer.getvalue())) as file:
        assert file.keys() == ["a;1"]


def test_rntuple_in_the_same_update(tmp_path):
    path = tmp_path / "out.root"
    with uproot.recreate(path) as file:
        file.update(
            {
                "a": histogram(0),
                "ntuple": {"x": np.arange(5)},
                "dir/b": histogram(1),
                "dir/ntuple": {"x": np.arange(3)},
                "dir/c": histogram(2),
            }
        )

    keys, _ = contents(path)
    assert keys["ntuple;1"] == ("ROOT::RNTuple", [0, 1, 2, 3, 4])
    assert keys["dir/ntuple;1"] == ("ROOT::RNTuple", [0, 1, 2])
    assert keys["dir/c;1"][0] == "TH1D"

    with uproot.update(path) as file:
        file["dir/ntuple"].extend({"x": np.arange(3, 6)})
        file["dir/d"] = histogram(3)
    keys, _ = contents(path)
    assert keys["dir/ntuple;1"] == ("ROOT::RNTuple", [0, 1, 2, 3, 4, 5])
    assert keys["dir/d;1"][0] == "TH1D"


def test_streamers_are_deduplicated(tmp_path):
    path = tmp_path / "out.root"
    first = to_TObjString("one")
    second = to_TObjString("two")
    (rawstreamer,) = [x for x in type(first).class_rawstreamers if x[2] == "TObjString"]
    # writables can list RawStreamerInfo objects instead of tuples
    second.class_rawstreamers = (uproot.writing._cascade.RawStreamerInfo(*rawstreamer),)
    with uproot.recreate(path) as file:
        file.update({"two": second, "one": first, "three": to_TObjString("three")})
        streamers = file.file._cascading.streamers._rawstreamers
        names = [(x.name, x.class_version) for x in streamers]
        assert len(names) == len(set(names))
    keys, _ = contents(path)
    assert keys["two;1"] == ("TObjString", "two")


def test_streamer_pairs_in_add_to_directory(tmp_path):
    with uproot.recreate(tmp_path / "out.root") as file:
        streamers = []
        pairs = set()
        for name in ("a", "b"):
            uproot.writing.identify.add_to_directory(
                histogram(0), name, file, streamers, streamer_pairs=pairs
            )
        assert len(streamers) == len(pairs)
        assert ("TH1D", 3) in pairs

        # without streamer_pairs, every streamer is collected (and deduplicated
        # by update_streamers), and the object is written with its directory
        unchecked = []
        uproot.writing.identify.add_to_directory(histogram(0), "c", file, unchecked)
        assert len(unchecked) == len(streamers)
        file.file.update_streamers(streamers)
    with uproot.open(tmp_path / "out.root") as file:
        assert file.keys() == ["a;1", "b;1", "c;1"]


def test_update_errors(tmp_path):
    path = tmp_path / "out.root"
    with uproot.recreate(path) as file:
        file["hist"] = histogram(0)
        with pytest.raises(TypeError, match="cannot make a directory named 'hist'"):
            file.update({"hist/inside": histogram(1)})
        # as with assignment, a cycle number can't name a new directory
        with pytest.raises(uproot.KeyInFileError):
            file.update({"dir;1/inside": histogram(1)})
        # nor can an empty path component
        with pytest.raises(uproot.KeyInFileError):
            file.update({"a//inside": histogram(1)})

    with pytest.raises(ValueError, match="closed file"):
        file.update({"late": histogram(2)})

    with uproot.open(path) as readonly:
        assert readonly.classnames() == {
            "hist;1": "TH1D",
            "dir;1;1": "TDirectory",
            "a;1": "TDirectory",
        }


def test_subdirectory_with_a_cycle_number_in_its_name(tmp_path):
    path = tmp_path / "out.root"
    with uproot.recreate(path) as file:
        file.mkdir("d;1")
        # the directory "d;1" is looked up as "d" with cycle 1, as with assignment
        with pytest.raises(uproot.KeyInFileError):
            file.update({"d;1/h": histogram(0)})
        file.mkdir("e")
        file.update({"e;1/h": histogram(0)})
    with uproot.open(path) as file:
        assert file["e"].keys() == ["h;1"]


def test_assignment_layout_is_unchanged(tmp_path):
    # a single assignment isn't sized up front, so it lays out the file as before
    path = tmp_path / "out.root"
    with uproot.recreate(path) as file:
        for name in "abcde":
            file[name] = name * 100
        locations = [
            file._cascading.data.get_key(name).seek_location for name in "abcde"
        ]
        assert file.file._cascading.freesegments.data.slices == ((1396, 1598),)
    assert locations == [1598, 1694, 1790, 1886, 1300]


def test_directory_write_without_cascade(tmp_path):
    with uproot.recreate(tmp_path / "out.root") as file:
        sub = file.mkdir("sub")
        root_cascading = file._cascading
        sub_cascading = sub._cascading
        sink = file.file.sink

        writes = []
        original = sink.write

        def record(location, serialization):
            writes.append(location)
            return original(location, serialization)

        sink.write = record
        root_cascading.header.modified_on = root_cascading.header.modified_on.replace(
            year=2000
        )
        sub_cascading.write(sink, cascade=False)
        assert writes == []  # nothing in the subdirectory changed
        root_cascading.write(sink, cascade=False)
        assert writes == [root_cascading.header.location]
        del sink.write


def test_directory_data_without_dirty_keys_is_not_rewritten():
    data = uproot.writing._cascade.DirectoryData(1000, 64, [])

    class Sink:
        def __init__(self):
            self.writes = []

        def write(self, location, serialization):
            self.writes.append((location, bytes(serialization)))

    sink = Sink()
    data.write(sink)
    assert sink.writes == [(1000, b"\x00\x00\x00\x00")]
    data.write(sink)
    assert sink.writes == [(1000, b"\x00\x00\x00\x00")]


def test_key_size_upper_bound():
    bound = uproot.writing._cascade._key_num_bytes_upper_bound
    exact = bound("name", "TH1D", "title")
    assert exact == uproot.reading._key_format_big.size + 5 + 4 + 5 + 4 + 5 + 5
    assert bound("name") == bound("name", "", "") - 10 + (
        uproot.writing._cascade._unknown_classname_and_title_bytes
    )
    assert bound("\u00e9") == bound("ab")


class CountingFile(io.BytesIO):
    def __init__(self):
        super().__init__()
        self.seeks = 0

    def seek(self, *args):
        self.seeks += 1
        return super().seek(*args)


def test_sink_skips_unneeded_seeks():
    file = CountingFile()
    sink = uproot.sink.file.FileSink(file)
    file.seeks = 0
    sink.write(0, b"abc")
    sink.write(3, b"def")  # already there
    assert file.seeks == 0
    sink.write(10, b"ghi")
    assert file.seeks == 1
    sink.flush()
    assert file.seeks == 1
    assert sink.read(3, 3) == b"def"
    sink.write(6, b"jkl")  # the read left the file at 6
    assert file.seeks == 2
    assert file.getvalue() == b"abcdefjkl\x00ghi"


def test_root_reads_the_result(tmp_path):
    ROOT = pytest.importorskip("ROOT")

    path = tmp_path / "out.root"
    keys = [f"var{i}/obs{j}" for i in range(30) for j in range(4)] + ["top"]
    items = objects(keys)
    with uproot.recreate(path, initial_directory_bytes=64) as file:
        file.update(items)
    with uproot.update(path) as file:
        file.update(objects(["var0/more", "var29/obs0", "late"]))

    file = ROOT.TFile.Open(str(path))
    try:
        assert not file.IsZombie()
        assert not file.TestBit(ROOT.TFile.kRecovered)
        for key, (values, _) in items.items():
            hist = file.Get(key)
            assert [hist.GetBinContent(i + 1) for i in range(len(values))] == list(
                values
            )
        assert file.Get("var29/obs0;2") and file.Get("late")
        assert file.Get("var0").GetListOfKeys().GetSize() == 5
    finally:
        file.Close()
