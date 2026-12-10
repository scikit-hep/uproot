# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import pytest

import uproot

ROOT = pytest.importorskip("ROOT")


def test_pyroot_histogram_is_written_as_is(tmp_path):
    # with ROOT 6.42 (cppjit), PyROOT histograms were not recognised and went
    # through the UHI path, which drops the title and rebuilds fEntries
    h = ROOT.TH1D("h", "my title", 3, 0, 3)
    h.Fill(1)
    h.Fill(1.5, 2.0)
    h.Fill(-5)
    with uproot.recreate(tmp_path / "out.root") as f:
        f["h"] = h
    with uproot.open(tmp_path / "out.root") as f:
        assert f["h"].member("fTitle") == "my title"
        assert f["h"].member("fEntries") == 3


def test_pyroot_tnamed_can_be_written(tmp_path):
    with uproot.recreate(tmp_path / "out.root") as f:
        f["n"] = ROOT.TNamed("n", "the title")
    with uproot.open(tmp_path / "out.root") as f:
        assert f["n"].member("fTitle") == "the title"


def test_pyroot_namespaced_class_can_be_written(tmp_path):
    # classes in a C++ namespace have a longer module, e.g. "cppjit.gbl.RooStats"
    with uproot.recreate(tmp_path / "out.root") as f:
        f["mc"] = ROOT.RooStats.ModelConfig("mc", "the title")
    with uproot.open(tmp_path / "out.root") as f:
        assert f.classnames() == {"mc;1": "RooStats::ModelConfig"}
    tf = ROOT.TFile.Open(str(tmp_path / "out.root"))
    assert tf.Get("mc").GetTitle() == "the title"
    tf.Close()
