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
