# BSD 3-Clause License; see https://github.com/scikit-hep/uproot5/blob/main/LICENSE

from __future__ import annotations

import gc
import os
import weakref

import numpy as np
import pytest

import uproot


def test_canonical_directory_handles_do_not_resurrect_deleted_keys(tmp_path):
    filename = os.path.join(tmp_path, "canonical.root")
    hist = (np.array([1.0]), np.array([0.0, 1.0]))

    with uproot.recreate(filename) as f:
        d = f.mkdir("d")
        d["h"] = hist
        d2 = f.file.root_directory["d"]
        assert d2 is d
        del d2["h"]
        d["g"] = hist

    with uproot.open(filename) as f:
        assert f.keys() == ["d;1", "d/g;1"]

    with uproot.update(filename) as f:
        d = f["d"]
        d2 = f.file.root_directory["d"]
        assert d2 is d
        del d2["g"]
        d["h2"] = hist

    with uproot.open(filename) as f:
        assert f.keys() == ["d;1", "d/h2;1"]


def test_delete_directory_invalidates_directory_and_children(tmp_path):
    filename = os.path.join(tmp_path, "deleted_dir.root")
    hist = (np.array([1.0]), np.array([0.0, 1.0]))
    x = np.arange(3, dtype=np.int32)

    with uproot.recreate(filename) as f:
        d = f.mkdir("d")
        sub = d.mkdir("sub")
        t = sub.mktree("t", {"x": np.int32})
        nt = d.mkrntuple("nt", {"x": np.int32})

        del f["d"]

        with pytest.raises(ValueError, match="deleted"):
            t.extend({"x": x})
        with pytest.raises(ValueError, match="deleted"):
            nt.extend({"x": x})
        with pytest.raises(ValueError, match="deleted"):
            d["h"] = hist
        with pytest.raises(ValueError, match="deleted"):
            sub["h"] = hist
        with pytest.raises(ValueError, match="deleted"):
            d.mkdir("nested")
        with pytest.raises(ValueError, match="deleted"):
            d.mktree("t2", {"x": np.int32})
        with pytest.raises(ValueError, match="deleted"):
            d.mkrntuple("nt2", {"x": np.int32})
        with pytest.raises(ValueError, match="deleted"):
            d.update({"h": hist})
        with pytest.raises(ValueError, match="deleted"):
            d.keys()
        with pytest.raises(ValueError, match="deleted"):
            d.values()
        with pytest.raises(ValueError, match="deleted"):
            d.items()
        with pytest.raises(ValueError, match="deleted"):
            d.classnames()
        with pytest.raises(ValueError, match="deleted"):
            d.iterkeys()
        with pytest.raises(ValueError, match="deleted"):
            len(d)
        with pytest.raises(ValueError, match="deleted"):
            _ = "nt" in d
        with pytest.raises(ValueError, match="deleted"):
            _ = d["nt"]

        d_recreated = f.mkdir("d")
        assert d_recreated is not d
        d_recreated["h"] = hist
        with pytest.raises(ValueError, match="deleted"):
            d["h2"] = hist

    with uproot.open(filename) as f:
        assert f.keys() == ["d;1", "d/h;1"]


def test_delete_directory_cycle_keeps_same_name_tree_live(tmp_path):
    filename = os.path.join(tmp_path, "dir_tree_cycle.root")
    x = np.arange(4, dtype=np.int32)

    with uproot.recreate(filename) as f:
        d = f.mkdir("d")
        t = f.mktree("d", {"x": np.int32})
        del f["d;1"]

        with pytest.raises(ValueError, match="deleted"):
            d.keys()

        t.extend({"x": x})

    with uproot.open(filename) as f:
        assert f.keys() == ["d;2"]
        assert f["d"]["x"].array(library="np").tolist() == [0, 1, 2, 3]


def test_delete_directory_after_reopen_invalidates_loaded_handles(tmp_path):
    filename = os.path.join(tmp_path, "reopened_deleted_dir.root")
    x = np.arange(3, dtype=np.int32)

    with uproot.recreate(filename) as f:
        sub = f.mkdir("d/sub")
        sub.mktree("t", {"x": np.int32})
        f.mkdir("d2/sub2")["h"] = (np.array([1.0]), np.array([0.0, 1.0]))

    with uproot.update(filename) as f:
        t = f["d/sub/t"]
        del f["d"]
        with pytest.raises(ValueError, match="deleted"):
            t.extend({"x": x})

        d2 = f["d2"]
        del f["d2"]
        with pytest.raises(ValueError, match="deleted"):
            d2.keys()


def test_unclosed_file_is_released_without_garbage_collection(tmp_path):
    filename = os.path.join(tmp_path, "unclosed.root")

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        f = uproot.recreate(filename)
        file_ref = weakref.ref(f.file)
        del f
        assert file_ref() is None
    finally:
        if gc_was_enabled:
            gc.enable()
