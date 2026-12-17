# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""Regression tests for issue #1541: keys with a slash in their name.

ROOT writes ``h.Write("a/b/c")`` as one key named ``a/b/c`` in the current
directory, not as nested directories. Uproot listed such a key in ``keys()``
but could not get it by that name, because it read the slashes as a path.
"""

from __future__ import annotations

import numpy as np
import pytest

import uproot


@pytest.fixture
def file_path(tmp_path):
    # Uproot writes "a/b" as nested directories, so write keys whose names have
    # the same length and put the slashes into the names afterwards.
    path = tmp_path / "slashes.root"
    hist = (np.array([1.0, 2.0]), np.array([0.0, 1.0, 2.0]))
    with uproot.recreate(path) as f:
        f["aZbZc"] = hist
        f["other"] = hist
        f["dir/xZy"] = hist
        f["dir/sub/h"] = hist

    data = path.read_bytes()
    assert data.count(b"aZbZc") == 2
    assert data.count(b"xZy") == 2
    path.write_bytes(data.replace(b"aZbZc", b"a/b/c").replace(b"xZy", b"x/y"))
    return path


@pytest.mark.parametrize("where", ["a/b/c", "a/b/c;1", "/a/b/c"])
def test_top_level(file_path, where):
    with uproot.open(file_path) as f:
        assert "a/b/c;1" in f.keys()
        assert where in f
        assert f.key(where).fName == "a/b/c"
        assert f[where].values().tolist() == [1.0, 2.0]
        assert f.classname_of(where) == "TH1D"
        assert f.class_of(where).__name__ == "Model_TH1D"
        assert f.streamer_of(where).name == "TH1D"


@pytest.mark.parametrize("where", ["dir/x/y", "dir/x/y;1"])
def test_in_directory(file_path, where):
    with uproot.open(file_path) as f:
        assert "dir/x/y;1" in f.keys()
        assert where in f
        assert f.key(where).fName == "x/y"
        assert f[where].values().tolist() == [1.0, 2.0]
        assert f.classname_of(where) == "TH1D"
        assert f["dir"]["x/y"].values().tolist() == [1.0, 2.0]


def test_paths_still_work(file_path):
    with uproot.open(file_path) as f:
        assert f["dir/sub/h"].values().tolist() == [1.0, 2.0]
        assert f.key("dir/sub/h").fName == "h"
        assert f.classname_of("dir/sub/h") == "TH1D"
        assert "a/b" not in f
        assert "a/b/c;x" not in f
        with pytest.raises(uproot.KeyInFileError):
            f["a/b"]


@pytest.fixture
def collision_path(tmp_path):
    # A top-level key "a/b" (cycle 1) next to a directory "a" that holds "b"
    # with cycles 1 and 2. Each has different contents.
    path = tmp_path / "collision.root"
    edges = np.array([0.0, 1.0, 2.0])
    with uproot.recreate(path) as f:
        f["aZb"] = (np.array([1.0, 2.0]), edges)
        f["a/b"] = (np.array([3.0, 4.0]), edges)
        f["a/b"] = (np.array([5.0, 6.0]), edges)

    data = path.read_bytes()
    assert data.count(b"aZb") == 2
    path.write_bytes(data.replace(b"aZb", b"a/b"))
    return path


def test_cycle_picks_key_or_path(collision_path):
    with uproot.open(collision_path) as f:
        assert "a/b;1" in f.keys()
        assert "a/b;2" in f.keys()
        assert f["a"].keys() == ["b;1", "b;2"]

        # the key named "a/b" has cycle 1, so it wins for no cycle and cycle 1
        for where in ["a/b", "a/b;1"]:
            assert where in f
            assert f[where].values().tolist() == [1.0, 2.0]
            assert f.key(where).fName == "a/b"

        # it has no cycle 2, so "a/b;2" is the path a -> b;2
        assert "a/b;2" in f
        assert f["a/b;2"].values().tolist() == [5.0, 6.0]
        assert f.key("a/b;2").fName == "b"
        assert f.key("a/b;2").fCycle == 2
        assert f.classname_of("a/b;2") == "TH1D"

        assert "a/b;3" not in f
        with pytest.raises(uproot.KeyInFileError):
            f["a/b;3"]


@pytest.fixture
def leading_slash_path(tmp_path):
    # ROOT's h.Write("/lead/h") makes one key named "/lead/h".
    path = tmp_path / "leading.root"
    with uproot.recreate(path) as f:
        f["ZleadZh"] = (np.array([1.0, 2.0]), np.array([0.0, 1.0, 2.0]))
        f["dir/h"] = (np.array([3.0, 4.0]), np.array([0.0, 1.0, 2.0]))

    data = path.read_bytes()
    assert data.count(b"ZleadZh") == 2
    path.write_bytes(data.replace(b"ZleadZh", b"/lead/h"))
    return path


@pytest.mark.parametrize("where", ["/lead/h", "/lead/h;1"])
def test_leading_slash(leading_slash_path, where):
    with uproot.open(leading_slash_path) as f:
        assert "/lead/h;1" in f.keys()
        assert where in f
        assert f.key(where).fName == "/lead/h"
        assert f[where].values().tolist() == [1.0, 2.0]
        assert f.classname_of(where) == "TH1D"
        assert f.title_of(where) == f.key(where).get().title
        # an ordinary path with a leading slash still works
        assert f["/dir/h"].values().tolist() == [3.0, 4.0]
