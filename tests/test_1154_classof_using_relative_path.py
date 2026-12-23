# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

import os

import pytest

import uproot
import skhep_testdata
import numpy as np


def test_descend_into_path_classname_of(tmp_path):
    filename = os.path.join(tmp_path, "test.root")

    with uproot.recreate(filename) as f:
        f.mktree("Tree", {"x": np.array([1, 2, 3, 4, 5])})

    with uproot.open(filename) as f:
        assert f.classname_of("Tree/x") == "TBranch"
        assert f.title_of("Tree/x").startswith("x/")
        assert f.class_of("Tree/x") == uproot.models.TBranch.Model_TBranch
        assert f.streamer_of("Tree/x").name == "TBranch"

    # check both colon and slash
    with uproot.open(
        skhep_testdata.data_path("uproot-small-evnt-tree-fullsplit.root")
    ) as f:
        assert f.classname_of("tree:evt") == "TBranchElement"
        assert f.classname_of("tree/evt") == "TBranchElement"


def test_descend_into_nested_directories_classname_of():
    with uproot.open(skhep_testdata.data_path("uproot-nesteddirs.root")) as g:
        assert g.classname_of("one/two/tree") == "TTree"
        assert g.classname_of("one/two/tree/Int64") == "TBranch"


def test_nested_key_metadata(tmp_path):
    path = tmp_path / "metadata.root"
    with uproot.recreate(path) as writable:
        writable["dir/label"] = "beam data"

    with uproot.open(path) as root:
        directory = root["dir"]
        requests = root.file.source.num_requests
        assert root.title_of("dir/label") == directory.title_of("label")
        assert root.classname_of("dir/label", encoded=True, version=1) == (
            directory.classname_of("label", encoded=True, version=1)
        )
        assert root.file.source.num_requests == requests
