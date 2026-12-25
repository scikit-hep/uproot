# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""Regression tests for keys with a colon in their name, below the top level.

Allpix Squared, for example, names its directories
``DetectorHistogrammer:detector1``. A path through such a name was split at
the colon in read-only files, and recursed forever in writable ones.
"""

from __future__ import annotations

import pytest
import skhep_testdata

import uproot


@pytest.fixture
def file_path(tmp_path):
    path = tmp_path / "colons.root"
    with uproot.recreate(path) as f:
        f["plots/hits:dut"] = "key"
        directory = f.mkdir("module:dut")
        directory["name"] = "in directory"
        tree = directory.mktree("events:raw", {"x": "int32"})
        tree.extend({"x": [1, 2, 3]})
    return path


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        ("plots/hits:dut", "key"),
        ("plots/hits:dut;1", "key"),
        ("module:dut/name", "in directory"),
        ("module:dut;1/name;1", "in directory"),
    ],
)
def test_read(file_path, where, expected):
    with uproot.open(file_path) as f:
        assert where in f
        assert f[where] == expected
        assert f.key(where).get() == expected
        assert f.classname_of(where) == "TObjString"


def test_read_tree(file_path):
    with uproot.open(file_path) as f:
        assert f["module:dut"].classname_of("events:raw") == "TTree"
        assert f["module:dut/events:raw"]["x"].array().tolist() == [1, 2, 3]
        assert f["module:dut/events:raw/x"].array().tolist() == [1, 2, 3]
        assert f.classname_of("module:dut/events:raw/x") == "TBranch"
        assert "module:dut/events" not in f
        # a branch has no TKey
        assert "module:dut/events:raw/x" not in f
        # paths that continue past an object that is not a directory
        assert "module:dut/events:raw/nope" not in f
        assert "module:dut/name/nope" not in f
        with pytest.raises(uproot.KeyInFileError):
            f["module:dut/events"]


def test_key_before_separator(tmp_path):
    path = tmp_path / "both.root"
    with uproot.recreate(path) as f:
        directory = f.mkdir("dir")
        directory["events:x"] = "key"
        tree = directory.mktree("events", {"x": "int32", "y": "int32"})
        tree.extend({"x": [1, 2, 3], "y": [4, 5, 6]})
        directory["module"] = "not a directory"
        directory.mkdir("module:dut")["name"] = "in directory"

    with uproot.open(path) as f:
        assert f["dir/events:x"] == "key"
        assert f.key("dir/events:x").fName == "events:x"
        assert f["dir/module:dut/name"] == "in directory"
        assert f.key("dir/module:dut/name").get() == "in directory"
        assert f["dir/events:y"].array().tolist() == [4, 5, 6]
        assert f.classname_of("dir/events:y") == "TBranch"
        assert f.classname_of("dir:module:dut/name") == "TObjString"


def test_read_root_file():
    where = "config/DetectorHistogrammer:detector1/file_name"
    with uproot.open(skhep_testdata.data_path("uproot-issue485.root")) as f:
        assert f"{where};1" in f.keys()
        assert f[where] == f["config"]["DetectorHistogrammer:detector1"]["file_name"]
        assert f.key(where).fName == "file_name"


@pytest.mark.parametrize("mode", [uproot.recreate, uproot.update])
def test_writable(file_path, mode):
    with mode(file_path) as f:
        f["top:key"] = "top"
        f["plots/hits:dut"] = "key"
        f["module:dut/status"] = "in directory"
        assert f["top:key"] == "top"
        assert f["top:key;1"] == "top"
        assert f["plots/hits:dut"] == "key"
        assert f["module:dut"]["status"] == "in directory"
        assert f["module:dut/status"] == "in directory"

        with pytest.raises(uproot.KeyInFileError, match="TBranch"):
            f["events:raw"]
        with pytest.raises(uproot.KeyInFileError, match="cycle"):
            f["top:key;9"]

        del f["top:key;1"]
        del f["module:dut/status"]
        assert "top:key" not in f
        assert "module:dut/status" not in f
