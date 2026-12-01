# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import contextlib

import numpy as np
import pytest

import uproot

ALL_KEYS = sorted(["d;1", "d/g;1", "d/h;1", "d/h;2", "d/nt;1", "d/tt;1", "g;1"])


def hist(values):
    return (
        np.array(values, dtype=np.float64),
        np.arange(len(values) + 1, dtype=np.float64),
    )


@pytest.fixture
def filename(tmp_path):
    filename = tmp_path / "delete_by_path.root"
    with uproot.recreate(filename) as f:
        f["d/h"] = hist([1.0])
        f["d/h"] = hist([2.0])
        f["d/g"] = hist([3.0])
        f.mktree("d/tt", {"x": np.int32}).extend({"x": np.arange(3, dtype=np.int32)})
        f["d/nt"] = {"x": np.arange(3, dtype=np.int32)}  # an RNTuple
        f["g"] = hist([4.0])
    return filename


def check_keys(f, expected):
    assert sorted(f.keys()) == expected
    # each remaining cycle of d/h still holds its own data
    for key in expected:
        if key.startswith("d/h;"):
            assert f[key].values().tolist() == [float(key[-1])]


@pytest.mark.parametrize(
    ("where", "deleted"),
    [
        ("d/h", ["d/h;2"]),  # latest cycle
        ("/d/h", ["d/h;2"]),
        ("d/h/", ["d/h;2"]),
        ("d//h", ["d/h;2"]),
        ("d/h;1", ["d/h;1"]),
        ("d/tt", ["d/tt;1"]),
        ("d/nt;1", ["d/nt;1"]),
        ("d/", [k for k in ALL_KEYS if k.startswith("d")]),
    ],
)
def test_delete_by_path(filename, where, deleted):
    expected = [k for k in ALL_KEYS if k not in deleted]

    with uproot.update(filename) as f:
        del f[where]
        check_keys(f, expected)

    with uproot.open(filename) as f:
        check_keys(f, expected)


@pytest.mark.parametrize(
    "where",
    ["d/nothere", "d/h;9", "d/tt/x", "d/tt:x", "d/nt/x", "/", "//"],
)
def test_delete_by_path_that_selects_nothing_raises(filename, where):
    with uproot.update(filename) as f:
        with pytest.raises(uproot.KeyInFileError):
            del f[where]
        check_keys(f, ALL_KEYS)

    with uproot.open(filename) as f:
        check_keys(f, ALL_KEYS)


CONTAINS = {
    "nothere": False,
    "g;1": True,
    "g;9": False,
    "d/h": True,
    "d/h;1": True,
    "d/h;2": True,
    "d/h;9": False,
    "d/h;foo": False,
    "/d/h": True,
    "d/tt": True,
    "d/tt;1": True,
    "d/nt": True,
    "d/nt;9": False,
    "d/nothere": False,
    "g/x": False,
    "nothere/h": False,
    "/": False,
    "//": False,
}


@pytest.mark.parametrize("mode", ["open", "update", "update-file-object"])
def test_contains_and_root_path(filename, mode):
    with contextlib.ExitStack() as stack:
        if mode == "open":
            f = stack.enter_context(uproot.open(filename))
        elif mode == "update":
            f = stack.enter_context(uproot.update(filename))
        else:
            fileobj = stack.enter_context(open(filename, "r+b"))
            f = stack.enter_context(uproot.update(fileobj))

        expected = dict(CONTAINS)
        if mode == "open":
            # ReadOnlyDirectory raises AttributeError for a path through a
            # non-directory (a separate bug)
            del expected["g/x"]
        assert {where: where in f for where in expected} == expected
        assert f["/"] is f

        if mode != "open":
            # checking membership must not load (and register) trees or RNTuples
            assert len(f._file._trees) == 0
            assert len(f._file._ntuples) == 0
