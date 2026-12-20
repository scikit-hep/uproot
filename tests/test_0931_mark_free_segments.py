# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

import struct

import numpy as np
import pytest

import uproot


def walk_records(path):
    # Step through the file the way TFile::Map does: every record starts with
    # its size, and a free gap starts with its size as a negative number.
    with open(path, "rb") as file:
        data = file.read()
    version, begin = struct.unpack(">ii", data[4:12])
    if version < 1000000:
        (end,) = struct.unpack(">i", data[12:16])
    else:
        (end,) = struct.unpack(">q", data[12:20])
    position, gaps = begin, 0
    while position < end:
        (num_bytes,) = struct.unpack(">i", data[position : position + 4])
        assert num_bytes != 0, f"no record and no free gap marker at {position}"
        if num_bytes < 0:
            gaps += 1
        position += abs(num_bytes)
    assert position == end
    return gaps


def test_ttree(tmp_path):
    path = tmp_path / "ttree.root"
    with uproot.recreate(path) as file:
        tree = file.mktree("tree", {"x": np.int64, "y": "var * float64"})
        for i in range(10):
            tree.extend({"x": np.arange(5), "y": [[1.0] * (i % 4)] * 5})
    assert walk_records(path) > 0


def test_update_and_delete(tmp_path):
    path = tmp_path / "update.root"
    with uproot.recreate(path) as file:
        for i in range(20):
            file[f"h{i}"] = np.histogram(np.arange(i + 1), bins=i + 1)
    with uproot.update(path) as file:
        for i in range(0, 20, 3):
            del file[f"h{i}"]
        file.mktree("tree", {"x": np.float32}).extend({"x": np.arange(10.0)})
    assert walk_records(path) > 0


def test_root_map_has_no_errors(tmp_path, capfd):
    ROOT = pytest.importorskip("ROOT")
    path = tmp_path / "map.root"
    with uproot.recreate(path) as file:
        file.mktree("tree", {"x": np.int64}).extend({"x": np.array([1, 2, 3])})
    ROOT.TFile(str(path)).Map()
    out = capfd.readouterr().out
    assert "TTree" in out
    assert "E R R O R" not in out


def test_gaps_too_small_for_a_marker(tmp_path):
    path = tmp_path / "small.root"
    with uproot.recreate(path) as file:
        file["h"] = np.histogram(np.arange(5), bins=5)

    class Sink:
        def __init__(self):
            self.writes = []

        def write(self, location, data):
            self.writes.append((location, bytes(data)))

    with uproot.update(path) as file:
        freesegments = file.file._cascading.freesegments
        end = freesegments.data.end
        freesegments.data.slices = ((end - 300, end - 298), (end - 200, end - 100))
        sink = Sink()
        freesegments.write(sink)
        freesegments.data.slices = ()

    assert (end - 200, struct.pack(">i", -100)) in sink.writes
    assert all(location != end - 300 for location, _ in sink.writes)
