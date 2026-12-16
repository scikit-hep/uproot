# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import contextlib
import warnings

import numpy
import pytest
import skhep_testdata

import uproot
from uproot.writing.identify import to_TAxis, to_TProfile2D, to_TProfile3D

hist = pytest.importorskip("hist")
boost_histogram = pytest.importorskip("boost_histogram")


def _write_and_read(tmp_path, obj, name="p"):
    filepath = tmp_path / f"{name}.root"
    with uproot.recreate(filepath) as f:
        f[name] = obj
    with uproot.open(filepath) as f:
        return f[name]


def _root_read(ROOT, tmp_path, obj, name="p"):
    filepath = tmp_path / f"uproot_{name}.root"
    with uproot.recreate(filepath) as f:
        f[name] = obj
    rfile = ROOT.TFile(str(filepath))
    out = rfile.Get(name)
    out.SetDirectory(ROOT.nullptr)
    rfile.Close()
    return out


def _root_write_and_read(ROOT, tmp_path, obj, name):
    filepath = tmp_path / f"root_{name}.root"
    rfile = ROOT.TFile(str(filepath), "RECREATE")
    obj.Write(name)
    rfile.Close()
    with uproot.open(filepath) as f:
        return f[name]


def test_issue_1534_wiso_reproducer(tmp_path):
    newfile = tmp_path / "issue_1534.root"

    h = hist.Hist(
        hist.axis.IntCategory([10, 20, 30]),
        hist.axis.Regular(100, 0.0, 10.0),
        storage=hist.storage.Mean(),
    )
    h.fill([10], [2.5], sample=[5.0])
    h.fill([20], [7.5], sample=[15.0])

    with uproot.recreate(newfile) as fout:
        fout["h"] = h

    with uproot.open(newfile) as fin:
        p2 = fin["h"]
        assert p2.classname == "TProfile2D"
        assert p2.member("fEntries") == 2.0

        vals = p2.values()
        assert vals[0, 25] == pytest.approx(5.0)
        assert vals[1, 75] == pytest.approx(15.0)

        h_roundtrip = p2.to_hist()
        assert h_roundtrip.storage_type is hist.storage.Mean
        assert h_roundtrip.values()[0, 25] == pytest.approx(5.0)
        assert h_roundtrip.values()[1, 75] == pytest.approx(15.0)


def test_write_tprofile2d_mean(tmp_path):
    newfile = tmp_path / "test_p2_mean.root"

    h = hist.Hist(
        hist.axis.Regular(4, 0.0, 4.0, name="x"),
        hist.axis.Regular(5, 0.0, 5.0, name="y"),
        storage=hist.storage.Mean(),
    )
    h.fill([1.0, 1.0], [2.0, 2.0], sample=[10.0, 20.0])
    h.fill([3.0], [4.0], sample=[30.0])

    with uproot.recreate(newfile) as fout:
        fout["p2"] = h

    with uproot.open(newfile) as fin:
        p2 = fin["p2"]
        assert p2.classname == "TProfile2D"
        assert p2.member("fEntries") == 3.0

        vals = p2.values()
        assert vals[1, 2] == pytest.approx(15.0)
        assert vals[3, 4] == pytest.approx(30.0)

        counts = p2.counts()
        assert counts[1, 2] == pytest.approx(2.0)
        assert counts[3, 4] == pytest.approx(1.0)

        h_roundtrip = p2.to_hist()
        assert h_roundtrip.storage_type is hist.storage.Mean
        assert h_roundtrip.values()[1, 2] == pytest.approx(15.0)
        assert h_roundtrip.values()[3, 4] == pytest.approx(30.0)


def test_write_tprofile2d_weighted_mean_and_categories(tmp_path):
    newfile = tmp_path / "test_p2_weighted.root"

    h = hist.Hist(
        hist.axis.IntCategory([10, 20, 30], name="cat"),
        hist.axis.Regular(5, 0.0, 5.0, name="y"),
        storage=hist.storage.WeightedMean(),
    )
    h.fill([10, 10], [1.0, 1.0], sample=[5.0, 15.0], weight=[1.0, 2.0])
    h.fill([20], [3.0], sample=[40.0], weight=[1.5])

    with uproot.recreate(newfile) as fout:
        fout["p2_w"] = h

    with uproot.open(newfile) as fin:
        p2_w = fin["p2_w"]
        assert p2_w.classname == "TProfile2D"
        assert p2_w.member("fEntries") == pytest.approx(4.5**2 / 7.25)

        vals = p2_w.values()
        assert vals[0, 1] == pytest.approx((1.0 * 5.0 + 2.0 * 15.0) / 3.0)
        assert vals[1, 3] == pytest.approx(40.0)

        h_roundtrip = p2_w.to_hist()
        assert h_roundtrip.storage_type is hist.storage.WeightedMean
        assert h_roundtrip.values()[0, 1] == pytest.approx(vals[0, 1])


def test_write_tprofile3d_mean(tmp_path):
    newfile = tmp_path / "test_p3_mean.root"

    h = hist.Hist(
        hist.axis.Regular(3, 0.0, 3.0, name="x"),
        hist.axis.Regular(3, 0.0, 3.0, name="y"),
        hist.axis.Regular(3, 0.0, 3.0, name="z"),
        storage=hist.storage.Mean(),
    )
    h.fill([1.0, 1.0], [1.0, 1.0], [1.0, 1.0], sample=[12.0, 24.0])

    with uproot.recreate(newfile) as fout:
        fout["p3"] = h

    with uproot.open(newfile) as fin:
        p3 = fin["p3"]
        assert p3.classname == "TProfile3D"
        assert p3.member("fEntries") == 2.0

        vals = p3.values()
        assert vals[1, 1, 1] == pytest.approx(18.0)

        h_roundtrip = p3.to_hist()
        assert h_roundtrip.storage_type is hist.storage.Mean
        assert h_roundtrip.values()[1, 1, 1] == pytest.approx(18.0)


def test_write_tprofile3d_weighted_mean_and_categories(tmp_path):
    newfile = tmp_path / "test_p3_weighted.root"

    h = hist.Hist(
        hist.axis.IntCategory([10, 20], name="cat"),
        hist.axis.Regular(3, 0.0, 3.0, name="y"),
        hist.axis.Regular(3, 0.0, 3.0, name="z"),
        storage=hist.storage.WeightedMean(),
    )
    h.fill([10], [1.0], [1.0], sample=[50.0], weight=[3.0])

    with uproot.recreate(newfile) as fout:
        fout["p3_w"] = h

    with uproot.open(newfile) as fin:
        p3_w = fin["p3_w"]
        assert p3_w.classname == "TProfile3D"
        assert p3_w.member("fEntries") == 1.0

        vals = p3_w.values()
        assert vals[0, 1, 1] == pytest.approx(50.0)

        h_roundtrip = p3_w.to_hist()
        assert h_roundtrip.storage_type is hist.storage.WeightedMean
        assert h_roundtrip.values()[0, 1, 1] == pytest.approx(50.0)


def test_tprofile2d_cern_root_roundtrip(tmp_path):
    orig_path = skhep_testdata.data_path("uproot-issue-227a.root")
    roundtrip_path = tmp_path / "roundtrip_p2.root"

    with uproot.open(orig_path) as orig_file:
        orig_p2 = orig_file["hprof2d"]
        h2 = orig_p2.to_boost()

    with uproot.recreate(roundtrip_path) as fout:
        fout["hprof2d"] = h2

    with uproot.open(roundtrip_path) as new_file:
        new_p2 = new_file["hprof2d"]

        for member in [
            "fEntries",
            "fTsumw",
            "fTsumw2",
            "fTsumwx",
            "fTsumwx2",
            "fTsumwy",
            "fTsumwy2",
            "fTsumwxy",
            "fTsumwz",
            "fTsumwz2",
            "fErrorMode",
        ]:
            assert orig_p2.member(member) == new_p2.member(member)

        (orig_raw,) = orig_p2.base(uproot.models.TArray.Model_TArray)
        (new_raw,) = new_p2.base(uproot.models.TArray.Model_TArray)
        numpy.testing.assert_allclose(orig_raw, new_raw)
        numpy.testing.assert_allclose(
            orig_p2.member("fBinEntries"), new_p2.member("fBinEntries")
        )
        numpy.testing.assert_allclose(orig_p2.member("fSumw2"), new_p2.member("fSumw2"))
        numpy.testing.assert_allclose(orig_p2.values(), new_p2.values())
        numpy.testing.assert_allclose(orig_p2.errors(), new_p2.errors())

    orig_p2._members["fSumw2"] = numpy.array([])
    b2_fallback = orig_p2.to_boost()
    assert b2_fallback.values().shape == (2, 3)
    numpy.testing.assert_allclose(b2_fallback.values(), orig_p2.values())


def test_tprofile3d_cern_root_roundtrip(tmp_path):
    orig_path = skhep_testdata.data_path("uproot-issue-227b.root")
    roundtrip_path = tmp_path / "roundtrip_p3.root"

    with uproot.open(orig_path) as orig_file:
        orig_p3 = orig_file["hprof3d"]
        h3 = orig_p3.to_boost()

    with uproot.recreate(roundtrip_path) as fout:
        fout["hprof3d"] = h3

    with uproot.open(roundtrip_path) as new_file:
        new_p3 = new_file["hprof3d"]

        for member in [
            "fEntries",
            "fTsumw",
            "fTsumw2",
            "fTsumwx",
            "fTsumwx2",
            "fTsumwy",
            "fTsumwy2",
            "fTsumwxy",
            "fTsumwz",
            "fTsumwz2",
            "fTsumwxz",
            "fTsumwyz",
            "fTsumwt",
            "fTsumwt2",
            "fErrorMode",
        ]:
            assert orig_p3.member(member) == new_p3.member(member)

        (orig_raw,) = orig_p3.base(uproot.models.TArray.Model_TArray)
        (new_raw,) = new_p3.base(uproot.models.TArray.Model_TArray)
        numpy.testing.assert_allclose(orig_raw, new_raw)
        numpy.testing.assert_allclose(
            orig_p3.member("fBinEntries"), new_p3.member("fBinEntries")
        )
        numpy.testing.assert_allclose(orig_p3.member("fSumw2"), new_p3.member("fSumw2"))
        numpy.testing.assert_allclose(orig_p3.values(), new_p3.values())
        numpy.testing.assert_allclose(orig_p3.errors(), new_p3.errors())

    orig_p3._members["fSumw2"] = numpy.array([])
    b3_fallback = orig_p3.to_boost()
    assert b3_fallback.values().shape == (2, 3, 4)
    numpy.testing.assert_allclose(b3_fallback.values(), orig_p3.values())


def test_recreate_copy_tprofile2d_and_3d(tmp_path):
    origfile = tmp_path / "orig.root"
    copyfile = tmp_path / "copy.root"

    h2 = hist.Hist(
        hist.axis.Regular(2, 0.0, 2.0),
        hist.axis.Regular(2, 0.0, 2.0),
        storage=hist.storage.Mean(),
    )
    h2.fill([0.5], [0.5], sample=[10.0])

    h3 = hist.Hist(
        hist.axis.Regular(2, 0.0, 2.0),
        hist.axis.Regular(2, 0.0, 2.0),
        hist.axis.Regular(2, 0.0, 2.0),
        storage=hist.storage.Mean(),
    )
    h3.fill([0.5], [0.5], [0.5], sample=[20.0])

    with uproot.recreate(origfile) as fout:
        fout["h2"] = h2
        fout["h3"] = h3

    with uproot.open(origfile) as fin:
        p2_read = fin["h2"]
        p3_read = fin["h3"]

        with uproot.recreate(copyfile) as fout:
            fout["h2_copy"] = p2_read
            fout["h3_copy"] = p3_read

    with uproot.open(copyfile) as fin:
        assert fin["h2_copy"].member("fEntries") == 1.0
        assert fin["h2_copy"].values()[0, 0] == pytest.approx(10.0)
        assert fin["h3_copy"].member("fEntries") == 1.0
        assert fin["h3_copy"].values()[0, 0, 0] == pytest.approx(20.0)


def test_mock_plottable_histogram_without_bases():
    class MockHist2:
        kind = "MEAN"
        axes = [
            uproot.writing.identify.to_TAxis("x", "", 2, 0, 2),
            uproot.writing.identify.to_TAxis("y", "", 2, 0, 2),
        ]

        def values(self, flow=False):
            return numpy.zeros((4, 4) if flow else (2, 2))

        def variances(self, flow=False):
            return None

        def counts(self, flow=False):
            return numpy.zeros((4, 4) if flow else (2, 2))

    with pytest.raises(
        NotImplementedError, match="2D PlottableHistogram with kind='MEAN'"
    ):
        uproot.writing.identify.to_writable(MockHist2())

    class MockHist3:
        kind = "MEAN"
        axes = [
            uproot.writing.identify.to_TAxis("x", "", 2, 0, 2),
            uproot.writing.identify.to_TAxis("y", "", 2, 0, 2),
            uproot.writing.identify.to_TAxis("z", "", 2, 0, 2),
        ]

        def values(self, flow=False):
            return numpy.zeros((4, 4, 4) if flow else (2, 2, 2))

        def variances(self, flow=False):
            return None

        def counts(self, flow=False):
            return numpy.zeros((4, 4, 4) if flow else (2, 2, 2))

    with pytest.raises(
        NotImplementedError, match="3D PlottableHistogram with kind='MEAN'"
    ):
        uproot.writing.identify.to_writable(MockHist3())


def test_write_th2_and_th3_count(tmp_path):
    newfile = tmp_path / "test_count.root"

    h2 = hist.Hist(hist.axis.Regular(2, 0.0, 2.0), hist.axis.Regular(2, 0.0, 2.0))
    h2.fill([0.5], [0.5])

    h3 = hist.Hist(
        hist.axis.Regular(2, 0.0, 2.0),
        hist.axis.Regular(2, 0.0, 2.0),
        hist.axis.Regular(2, 0.0, 2.0),
    )
    h3.fill([0.5], [0.5], [0.5])

    with uproot.recreate(newfile) as fout:
        fout["h2"] = h2
        fout["h3"] = h3

    with uproot.open(newfile) as fin:
        assert fin["h2"].classname == "TH2D"
        assert fin["h3"].classname == "TH3D"


def _make_profile_2d(
    sumt2,
    sumt=3.0,
    entries=1.0,
    sumw2=5.0,
    fErrorMode=0,
    x_labels=None,
    xaxis=None,
    yaxis=None,
    underflow_weight=0.0,
):
    # 2x2 interior bins => 4x4 total with flow, index 5 is interior (1, 1)
    data = numpy.zeros((4, 4))
    bin_entries = numpy.zeros((4, 4))
    sumw2_arr = numpy.zeros((4, 4))
    bin_sumw2_arr = numpy.zeros((4, 4))
    data[1, 1] = sumt
    bin_entries[1, 1] = entries
    sumw2_arr[1, 1] = sumt2
    bin_sumw2_arr[1, 1] = 0.0 if sumw2 is None else sumw2
    if underflow_weight != 0.0:
        bin_entries[0, 1] = underflow_weight
    if xaxis is None:
        xaxis = to_TAxis(
            fName="xaxis",
            fTitle="",
            fNbins=2,
            fXmin=0.0,
            fXmax=2.0,
            fLabels=x_labels,
        )
    if yaxis is None:
        yaxis = to_TAxis(fName="yaxis", fTitle="", fNbins=2, fXmin=0.0, fXmax=2.0)
    return to_TProfile2D(
        fName="p2",
        fTitle="",
        data=data.T.reshape(-1),
        fEntries=entries + underflow_weight,
        fTsumw=entries,
        fTsumw2=entries if sumw2 is None else sumw2,
        fTsumwx=0.5 * entries,
        fTsumwx2=0.25 * entries,
        fTsumwy=0.5 * entries,
        fTsumwy2=0.25 * entries,
        fTsumwxy=0.25 * entries,
        fTsumwz=sumt,
        fTsumwz2=sumt2,
        fSumw2=sumw2_arr.T.reshape(-1),
        fBinEntries=bin_entries.T.reshape(-1),
        fBinSumw2=(
            numpy.array([], dtype=numpy.float64)
            if sumw2 is None
            else bin_sumw2_arr.T.reshape(-1)
        ),
        fXaxis=xaxis,
        fYaxis=yaxis,
        fErrorMode=fErrorMode,
    )


def _make_profile_3d(
    sumt2,
    sumt=3.0,
    entries=1.0,
    sumw2=5.0,
    fErrorMode=0,
    x_labels=None,
    xaxis=None,
    underflow_weight=0.0,
):
    # 2x2x2 interior bins => 4x4x4 total with flow, index (1, 1, 1)
    data = numpy.zeros((4, 4, 4))
    bin_entries = numpy.zeros((4, 4, 4))
    sumw2_arr = numpy.zeros((4, 4, 4))
    bin_sumw2_arr = numpy.zeros((4, 4, 4))
    data[1, 1, 1] = sumt
    bin_entries[1, 1, 1] = entries
    sumw2_arr[1, 1, 1] = sumt2
    bin_sumw2_arr[1, 1, 1] = 0.0 if sumw2 is None else sumw2
    if underflow_weight != 0.0:
        bin_entries[0, 1, 1] = underflow_weight
    if xaxis is None:
        xaxis = to_TAxis(
            fName="xaxis",
            fTitle="",
            fNbins=2,
            fXmin=0.0,
            fXmax=2.0,
            fLabels=x_labels,
        )
    yaxis = to_TAxis(fName="yaxis", fTitle="", fNbins=2, fXmin=0.0, fXmax=2.0)
    zaxis = to_TAxis(fName="zaxis", fTitle="", fNbins=2, fXmin=0.0, fXmax=2.0)
    return to_TProfile3D(
        fName="p3",
        fTitle="",
        data=data.T.reshape(-1),
        fEntries=entries + underflow_weight,
        fTsumw=entries,
        fTsumw2=entries if sumw2 is None else sumw2,
        fTsumwx=0.5 * entries,
        fTsumwx2=0.25 * entries,
        fTsumwy=0.5 * entries,
        fTsumwy2=0.25 * entries,
        fTsumwxy=0.25 * entries,
        fTsumwz=0.5 * entries,
        fTsumwz2=0.25 * entries,
        fTsumwxz=0.25 * entries,
        fTsumwyz=0.25 * entries,
        fTsumwt=sumt,
        fTsumwt2=sumt2,
        fSumw2=sumw2_arr.T.reshape(-1),
        fBinEntries=bin_entries.T.reshape(-1),
        fBinSumw2=(
            numpy.array([], dtype=numpy.float64)
            if sumw2 is None
            else bin_sumw2_arr.T.reshape(-1)
        ),
        fXaxis=xaxis,
        fYaxis=yaxis,
        fZaxis=zaxis,
        fErrorMode=fErrorMode,
    )


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    "case",
    ["unchanged", "copy", "added", "filled", "rebinned"],
)
def test_tprofile2d_3d_stale_metadata(tmp_path, ndim, case):
    axes = [hist.axis.Regular(4, 0.0, 4.0) for _ in range(ndim)]
    h = hist.Hist(*axes, storage=hist.storage.WeightedMean())
    coords = ([0.5, 1.5],) * ndim
    h.fill(*coords, sample=[1.0, 2.0], weight=[2.0, 1.0])
    # Set explicit ROOT-like stats that differ from bin centers
    h.metadata = {
        "fEntries": 2,
        "fTsumwx": 0.8,
        "fTsumwx2": 0.4,
        "fTsumwy": 0.9,
        "fTsumwy2": 0.5,
        "fTsumwxy": 0.7,
        "fErrorMode": "s",
    }
    if ndim == 3:
        h.metadata.update(
            {
                "fTsumwz": 1.1,
                "fTsumwz2": 0.6,
                "fTsumwxz": 0.85,
                "fTsumwyz": 0.95,
            }
        )

    read = _write_and_read(tmp_path, h, f"orig_{ndim}")
    assert read.member("fEntries") == 2
    assert read.member("fTsumwx") == 0.8
    assert read.member("fErrorMode") == 1

    bh = read.to_hist()
    if case == "copy":
        bh = bh.copy()
    elif case == "added":
        bh = bh + bh
    elif case == "filled":
        bh.fill(*(([2.5],) * ndim), sample=[5.0], weight=[1.0])
    elif case == "rebinned":
        bh = bh[::2j, ...]

    rt = _write_and_read(tmp_path, bh, f"rt_{ndim}_{case}")
    # fErrorMode stays intact even when bins change
    assert rt.member("fErrorMode") == 1
    if case in ("unchanged", "copy"):
        assert rt.member("fEntries") == 2
        assert rt.member("fTsumwx") == 0.8
        assert rt.member("fTsumwy") == 0.9
        assert rt.member("fTsumwxy") == 0.7
        if ndim == 3:
            assert rt.member("fTsumwz") == 1.1
            assert rt.member("fTsumwxz") == 0.85
    elif case == "added":
        assert rt.member("fEntries") == pytest.approx(6.0**2 / 10.0)
        assert rt.member("fTsumwx") == pytest.approx(2.0 * (2.0 * 0.5 + 1.0 * 1.5))
    elif case == "filled":
        assert rt.member("fEntries") == pytest.approx(4.0**2 / 6.0)
        assert rt.member("fTsumwx") == pytest.approx(2.0 * 0.5 + 1.0 * 1.5 + 1.0 * 2.5)
    elif case == "rebinned":
        assert rt.member("fEntries") == pytest.approx(3.0**2 / 5.0)
        assert rt.member("fTsumwx") == pytest.approx(3.0 * 1.0)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("storage", ["Mean", "WeightedMean"])
def test_tprofile2d_3d_non_dict_metadata(tmp_path, ndim, storage):
    axes = [hist.axis.Regular(3, 0.0, 3.0) for _ in range(ndim)]
    h = hist.Hist(
        *axes, storage=getattr(hist.storage, storage)(), metadata="not a dict"
    )
    h.fill(*(([0.5, 5.0],) * ndim), sample=[1.0, 2.0])
    p = _write_and_read(tmp_path, h, f"nondict_{ndim}_{storage}")
    assert p.member("fEntries") == 2.0
    assert p.member("fTsumw") == 1.0


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("use_str_cat", [False, True])
def test_tprofile2d_3d_weighted_empty_bins(tmp_path, ndim, use_str_cat):
    axes = [
        (
            hist.axis.StrCategory(["a", "b", "c"])
            if use_str_cat
            else hist.axis.Regular(3, 0.0, 3.0)
        ),
        hist.axis.Regular(5, 0.0, 5.0),
    ]
    if ndim == 3:
        axes.append(hist.axis.Regular(7, 0.0, 7.0))

    h = hist.Hist(*axes, storage=hist.storage.WeightedMean())
    xval = ["a", "a"] if use_str_cat else [0.5, 0.5]
    coords = [xval, [1.5, 1.5]]
    if ndim == 3:
        coords.append([2.5, 2.5])
    h.fill(*coords, sample=[1.0, 3.0], weight=[2.0, 1.0])

    p = _write_and_read(tmp_path, h, f"wempty_{ndim}_{use_str_cat}")
    out = p.to_hist()
    sumw2 = out.view(flow=True)["sum_of_weights_squared"]
    assert not numpy.isnan(sumw2).any()
    assert sumw2.sum() == pytest.approx(5.0)
    assert out.counts()[(0, 1, 2)[:ndim]] == pytest.approx(9.0 / 5.0)

    rt = _write_and_read(tmp_path, out, f"wempty_rt_{ndim}_{use_str_cat}")
    assert numpy.isfinite(rt.member("fBinSumw2")).all()
    assert rt.member("fTsumw2") == pytest.approx(5.0)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    ("kwargs", "expected", "warning"),
    [
        ({"sumt2": 4.0}, -5.0, "from negative weights"),
        ({"sumt2": 9.0 * (1 - 1e-15)}, 0.0, None),
        (
            {
                "sumt2": 2.3**2 * 1e7 * (1 - 5e-10),
                "sumt": 2.3e7,
                "entries": 1e7,
                "sumw2": None,
            },
            0.0,
            None,
        ),
    ],
    ids=["negative", "round-off", "round-off-many-fills"],
)
def test_tprofile2d_3d_negative_weights_and_roundoff(
    tmp_path, ndim, kwargs, expected, warning
):
    maker = _make_profile_2d if ndim == 2 else _make_profile_3d
    p = _write_and_read(tmp_path, maker(**kwargs), f"neg_{ndim}")
    with (
        pytest.warns(UserWarning, match=warning)
        if warning
        else contextlib.nullcontext()
    ):
        h = p.to_hist()
    view = h.view(flow=True)
    field = (
        "_sum_of_weighted_deltas_squared" if p.weighted else "_sum_of_deltas_squared"
    )
    idx = (1,) * ndim
    assert view[field][idx] == pytest.approx(expected)
    if expected != 0:
        rt = _write_and_read(tmp_path, h, f"neg_rt_{ndim}")
        assert rt.values(flow=True) == pytest.approx(p.values(flow=True))
        assert rt.errors(flow=True) == pytest.approx(p.errors(flow=True))
        assert rt.errors(flow=True, error_mode="s") == pytest.approx(
            p.errors(flow=True, error_mode="s")
        )


@pytest.mark.parametrize("ndim", [2, 3])
def test_tprofile2d_3d_negative_total_weight_and_zero_sum_bins(tmp_path, ndim):
    axes = [hist.axis.Regular(2, 0.0, 2.0) for _ in range(ndim)]

    # Negative total weight in WeightedMean and Mean
    h_neg = hist.Hist(*axes, storage=hist.storage.WeightedMean())
    pts = ([0.5, 0.5, 1.5],) + ([0.5, 0.5, 0.5],) * (ndim - 1)
    h_neg.fill(*pts, sample=[2.0, 4.0, 1.0], weight=[-1.0, -2.0, -0.5])
    p_neg = _write_and_read(tmp_path, h_neg, f"neg_tot_{ndim}")
    t_sum = "fTsumwz" if ndim == 2 else "fTsumwt"
    t_sum2 = "fTsumwz2" if ndim == 2 else "fTsumwt2"
    assert p_neg.member("fTsumw") == pytest.approx(-3.5)
    assert p_neg.member(t_sum) == pytest.approx(-10.5)
    assert p_neg.member(t_sum2) == pytest.approx(-36.5)

    # Zero-sum-of-weights bin alongside a normal bin (never NaN or RuntimeWarning)
    h_zero = hist.Hist(*axes, storage=hist.storage.WeightedMean())
    h_zero.fill(*pts, sample=[2.0, 3.0, 5.0], weight=[1.0, -1.0, 2.0])
    with pytest.warns(UserWarning, match="weights that sum to zero") as record:
        p_zero = _write_and_read(tmp_path, h_zero, f"zero_sum_{ndim}")
    assert record[0].filename == __file__
    assert numpy.isfinite(p_zero.member("fSumw2")).all()
    assert p_zero.member("fTsumw2") == pytest.approx(6.0)
    assert p_zero.member(t_sum) == pytest.approx(10.0)
    assert p_zero.member(t_sum2) == pytest.approx(50.0)

    # Lost bin after hitting zero weight and refilling (all in bin 0.5)
    same_bin = ([0.5, 0.5, 0.5],) * ndim
    h_lost = hist.Hist(*axes, storage=hist.storage.WeightedMean())
    h_lost.fill(*same_bin, sample=[1.0, 3.0, 2.0], weight=[1.0, -1.0, 1.0])
    with pytest.warns(UserWarning, match="summed to zero"):
        p_lost = _write_and_read(tmp_path, h_lost, f"lost_{ndim}")
    assert numpy.isfinite(p_lost.member("fSumw2")).all()
    assert p_lost.values()[(0,) * ndim] == 0.0

    # Zero sum of weights with nonzero sum(w*t) when reading from ROOT
    maker = _make_profile_2d if ndim == 2 else _make_profile_3d
    p_root_zero = _write_and_read(
        tmp_path,
        maker(-8.0, sumt=-2.0, entries=0.0, sumw2=2.0),
        f"root_zero_{ndim}",
    )
    with (
        pytest.warns(UserWarning, match="negative sum of squared deviations"),
        pytest.warns(UserWarning, match="zero sum of weights") as rec,
    ):
        h_rz = p_root_zero.to_hist()
    assert all(r.filename == __file__ for r in rec)
    assert h_rz.view(flow=True)["_sum_of_weighted_deltas_squared"][(1,) * ndim] == -8.0


@pytest.mark.parametrize("ndim", [2, 3])
def test_tprofile2d_3d_flow_bins_and_error_mode(tmp_path, ndim):
    axes = [hist.axis.Regular(2, 0.0, 2.0) for _ in range(ndim)]
    h = hist.Hist(*axes, storage=hist.storage.Mean())
    # 1 interior fill + 2 flow fills
    h.fill(*(([0.5, -1.0, 5.0],) * ndim), sample=[2.0, 3.0, 4.0])
    p = _write_and_read(tmp_path, h, f"flow_{ndim}")
    assert p.member("fEntries") == 3.0
    assert p.member("fTsumw") == 1.0

    for value, expected in [("", 0), ("s", 1), ("i", 2), ("G", 3), (2, 2), (None, 0)]:
        h.metadata = {"fErrorMode": value}
        assert (
            _write_and_read(tmp_path, h, f"em_{ndim}_{expected}").member("fErrorMode")
            == expected
        )

    h.metadata = {"fErrorMode": "x"}
    with pytest.raises(ValueError, match="error_mode must be"):
        _write_and_read(tmp_path, h, f"em_bad_{ndim}")


@pytest.mark.parametrize("ndim", [2, 3])
def test_tprofile2d_3d_labeled_axes_underflow_and_coords(tmp_path, ndim):
    labels = uproot.writing.identify._to_fLabels(["a", "b"])
    # Custom [10, 12] domain on labeled x axis => edges != [0, 1, 2]
    xaxis = to_TAxis(
        fName="xaxis",
        fTitle="",
        fNbins=2,
        fXmin=10.0,
        fXmax=12.0,
        fLabels=labels,
    )
    if ndim == 2:
        raw_p = _make_profile_2d(
            10.0, sumt=3.0, entries=2.0, sumw2=None, xaxis=xaxis, underflow_weight=1.0
        )
        raw_p._members["fTsumwx"] = 2 * 10.5
        raw_p._members["fTsumwx2"] = 2 * 10.5**2
        raw_p._members["fTsumwxy"] = 2 * 10.5 * 0.5
    else:
        raw_p = _make_profile_3d(
            10.0, sumt=3.0, entries=2.0, sumw2=None, xaxis=xaxis, underflow_weight=1.0
        )
        raw_p._members["fTsumwx"] = 2 * 10.5
        raw_p._members["fTsumwx2"] = 2 * 10.5**2
        raw_p._members["fTsumwxy"] = 2 * 10.5 * 0.5
        raw_p._members["fTsumwxz"] = 2 * 10.5 * 0.5

    p = _write_and_read(tmp_path, raw_p, f"lbl_{ndim}")
    with pytest.warns(UserWarning, match="underflow bin of labeled axis"):
        h = p.to_hist()

    assert "fTsumw" in h.metadata
    assert "fTsumwx" not in h.metadata
    assert "fTsumwx2" not in h.metadata
    assert "fTsumwxy" not in h.metadata
    if ndim == 3:
        assert "fTsumwxz" not in h.metadata
        assert "fTsumwz" in h.metadata
        assert "fTsumwyz" in h.metadata
    assert "fTsumwy" in h.metadata

    rt = _write_and_read(tmp_path, h, f"lbl_rt_{ndim}")
    # X mean is now in [0, 2] coordinates (bin center 0.5), NOT 10.5
    assert rt.member("fTsumwx") == pytest.approx(2.0 * 0.5)
    assert rt.member("fTsumwy") == pytest.approx(2.0 * 0.5)


class _AxisSpec:
    """A hist axis and its ROOT equivalent, filled at bin centers or in flow bins."""

    def __init__(self, hist_axis, edges, hist_coords, labels=None):
        self.hist_axis = hist_axis
        self.edges = numpy.asarray(edges, dtype=numpy.float64)
        self.labels = labels
        # maps bin index (-1 = underflow, n = overflow) to the hist fill coordinate
        self.hist_coords = hist_coords

    @property
    def nbins(self):
        return len(self.edges) - 1

    def indices(self):
        traits = self.hist_axis.traits
        return list(range(-1 if traits.underflow else 0, self.nbins)) + (
            [self.nbins] if traits.overflow else []
        )

    def root_coord(self, index):
        if index < 0:
            return self.edges[0] - 0.5
        if index >= self.nbins:
            return self.edges[-1] + 0.5
        return 0.5 * (self.edges[index] + self.edges[index + 1])


def _regular(n, lo, hi, flow=True):
    edges = numpy.linspace(lo, hi, n + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    coords = {-1: lo - 0.5, n: hi + 0.5, **dict(enumerate(centers))}
    return _AxisSpec(
        hist.axis.Regular(n, lo, hi, underflow=flow, overflow=flow), edges, coords
    )


def _variable(edges):
    edges = numpy.asarray(edges, dtype=numpy.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n = len(centers)
    coords = {-1: edges[0] - 0.5, n: edges[-1] + 0.5, **dict(enumerate(centers))}
    return _AxisSpec(hist.axis.Variable(edges), edges, coords)


def _integer(lo, hi):
    n = hi - lo
    coords = {-1: lo - 1, n: hi, **{i: lo + i for i in range(n)}}
    return _AxisSpec(hist.axis.Integer(lo, hi), numpy.arange(lo, hi + 1), coords)


def _category(values, other):
    axis = (
        hist.axis.StrCategory(values)
        if isinstance(values[0], str)
        else hist.axis.IntCategory(values)
    )
    n = len(values)
    coords = {n: other, **dict(enumerate(values))}
    return _AxisSpec(axis, numpy.arange(n + 1), coords, labels=[str(v) for v in values])


_PYROOT_AXES = {
    "regular-variable": lambda: [
        _regular(3, 0.0, 3.0),
        _variable([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        _regular(7, 0.0, 7.0),
    ],
    "categories-integer-noflow": lambda: [
        _category([10, 20, 30], 99),
        _integer(-2, 3),
        _regular(7, 0.0, 7.0, flow=False),
    ],
    "noflow-strcategory-integer": lambda: [
        _regular(3, 0.0, 3.0, flow=False),
        _category(["a", "b", "c", "d", "e"], "zz"),
        _integer(0, 7),
    ],
}


def _fill_pyroot_pair(ROOT, ndim, storage, axes_name, seed=42, nfills=300):
    """Fill the same data into a hist object and an equivalent ROOT profile."""
    rng = numpy.random.default_rng(seed)
    specs = _PYROOT_AXES[axes_name]()[:ndim]
    h = hist.Hist(
        *(s.hist_axis for s in specs), storage=getattr(hist.storage, storage)()
    )

    cls = ROOT.TProfile2D if ndim == 2 else ROOT.TProfile3D
    args = []
    for s in specs:
        args.extend([s.nbins, s.edges])
    ref = cls(f"ref_{ndim}_{storage}_{axes_name}", "", *args)
    ref.SetDirectory(ROOT.nullptr)
    if storage == "WeightedMean":
        ref.Sumw2()

    indices = [rng.choice(s.indices(), nfills) for s in specs]
    values = rng.normal(5.0, 2.0, nfills)
    weights = (
        # continuous, so that no bin's weights sum exactly to zero, which
        # boost-histogram can't represent (tested separately above)
        rng.uniform(-1.0, 2.0, nfills)
        if storage == "WeightedMean"
        else numpy.ones(nfills)
    )

    hist_coords = [[s.hist_coords[i] for i in idx] for s, idx in zip(specs, indices)]
    if storage == "WeightedMean":
        h.fill(*hist_coords, sample=values, weight=weights)
    else:
        h.fill(*hist_coords, sample=values)
    for k in range(nfills):
        coords = [float(s.root_coord(idx[k])) for s, idx in zip(specs, indices)]
        ref.Fill(*coords, float(values[k]), float(weights[k]))

    root_axes = [ref.GetXaxis(), ref.GetYaxis(), ref.GetZaxis()]
    for s, root_axis in zip(specs, root_axes):
        for i, label in enumerate(s.labels or []):
            root_axis.SetBinLabel(i + 1, label)

    return h, ref


def _spread_is_roundoff(profile, b):
    # with option "s", GetBinError is the spread of the values in the bin
    profile.SetErrorOption("s")
    return profile.GetBinError(b) <= 1e-6 * (1.0 + abs(profile.GetBinContent(b)))


def _assert_same_bins(ROOT, got, expected):
    assert got.GetNcells() == expected.GetNcells()
    # Bins whose values are all the same (e.g. single-entry bins) have a spread
    # of zero up to round-off, which depends on how the sums were accumulated
    # and on the platform. ROOT's option "i" gives 1/sqrt(12 neff) when the
    # spread is exactly zero, but the round-off itself otherwise.
    roundoff = {
        b
        for b in range(expected.GetNcells())
        if expected.GetBinEffectiveEntries(b) > 0
        and _spread_is_roundoff(got, b)
        and _spread_is_roundoff(expected, b)
    }
    for option in ("", "s", "i", "g"):
        got.SetErrorOption(option)
        expected.SetErrorOption(option)
        for b in range(expected.GetNcells()):
            assert got.GetBinContent(b) == pytest.approx(
                expected.GetBinContent(b), rel=1e-6, abs=1e-9
            )
            if option == "i" and b in roundoff:
                uniform = 1.0 / numpy.sqrt(12.0 * expected.GetBinEffectiveEntries(b))
                for error in (got.GetBinError(b), expected.GetBinError(b)):
                    assert error <= 1e-6 or error == pytest.approx(
                        uniform
                    ), f"bin {b}, error option 'i'"
                continue
            assert got.GetBinError(b) == pytest.approx(
                expected.GetBinError(b), rel=1e-6, abs=1e-6, nan_ok=True
            ), f"bin {b}, error option {option!r}"
            assert got.GetBinEntries(b) == pytest.approx(
                expected.GetBinEntries(b), rel=1e-6, abs=1e-9
            )
            assert got.GetBinEffectiveEntries(b) == pytest.approx(
                expected.GetBinEffectiveEntries(b), rel=1e-6, abs=1e-9
            )
    got.SetErrorOption("")
    expected.SetErrorOption("")


def _assert_same_stats(got, expected, ndim, entries=True):
    if entries:
        assert got.GetEntries() == pytest.approx(expected.GetEntries())
    assert got.GetEffectiveEntries() == pytest.approx(expected.GetEffectiveEntries())
    for ax in (1, 2, 3):
        assert got.GetMean(ax) == pytest.approx(expected.GetMean(ax))
        assert got.GetStdDev(ax) == pytest.approx(expected.GetStdDev(ax))
    nstats = 9 if ndim == 2 else 13
    got_stats = numpy.zeros(nstats, dtype=numpy.float64)
    expected_stats = numpy.zeros(nstats, dtype=numpy.float64)
    got.GetStats(got_stats)
    expected.GetStats(expected_stats)
    assert got_stats == pytest.approx(expected_stats)


def _assert_add_and_merge(ROOT, got, ref, ndim):
    expected = ref.Clone(f"{ref.GetName()}_sum")
    expected.Add(ref)

    added = got.Clone(f"{got.GetName()}_added")
    added.Add(ref)
    _assert_same_bins(ROOT, added, expected)

    merged = got.Clone(f"{got.GetName()}_merged")
    others = ROOT.TList()
    others.Add(ref)
    merged.Merge(others)
    _assert_same_bins(ROOT, merged, expected)
    _assert_same_stats(merged, expected, ndim, entries=False)


@pytest.mark.parametrize("axes_name", list(_PYROOT_AXES))
@pytest.mark.parametrize("storage", ["Mean", "WeightedMean"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_tprofile2d_3d_pyroot_parity(tmp_path, ndim, storage, axes_name):
    ROOT = pytest.importorskip("ROOT")
    h, ref = _fill_pyroot_pair(ROOT, ndim, storage, axes_name)
    name = f"{ndim}_{storage}_{axes_name}"

    # hist -> uproot -> ROOT agrees with the same data filled in ROOT
    written = _root_read(ROOT, tmp_path, h, f"fresh_{name}")
    _assert_same_bins(ROOT, written, ref)
    # WeightedMean estimates fEntries as (sum w)^2 / sum(w^2), which differs from ROOT's fill count
    _assert_same_stats(written, ref, ndim, entries=storage == "Mean")
    _assert_add_and_merge(ROOT, written, ref, ndim)

    # ROOT -> uproot -> hist -> uproot -> ROOT reproduces the original
    u_ref = _root_write_and_read(ROOT, tmp_path, ref, f"root_{name}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "some bins have a negative sum", UserWarning)
        warnings.filterwarnings("ignore", "some bins have a zero sum", UserWarning)
        h_rt = u_ref.to_hist()
    roundtrip = _root_read(ROOT, tmp_path, h_rt, f"q_{name}")
    _assert_same_bins(ROOT, roundtrip, ref)
    _assert_same_stats(roundtrip, ref, ndim)
    _assert_add_and_merge(ROOT, roundtrip, ref, ndim)


@pytest.mark.parametrize("name", ["hprof", "hprof2d"])
def test_profile_to_boost_metadata_none(name):
    path = (
        "uproot-hepdata-example.root" if name == "hprof" else "uproot-issue-227a.root"
    )
    with uproot.open(skhep_testdata.data_path(path)) as f:
        p = f[name]
        default = p.to_boost()
        out = p.to_boost(metadata=None, axis_metadata=None)
    assert out == default
    assert out.name == default.name


def test_bins_fingerprint_depends_on_shape():
    # the same edges and (empty) bins, split differently between the axes
    a = hist.Hist(
        hist.axis.Variable([0.0, 1.0]),
        hist.axis.Variable([2.0, 3.0, 4.0]),
        storage=hist.storage.Mean(),
    )
    b = hist.Hist(
        hist.axis.Variable([0.0, 1.0, 2.0]),
        hist.axis.Variable([3.0, 4.0]),
        storage=hist.storage.Mean(),
    )
    fingerprint = uproot.behaviors.TProfile._bins_fingerprint
    assert fingerprint(a) != fingerprint(b)


class _ProfileLike:
    # a non-boost-histogram MEAN histogram with the members of an Uproot TProfile*
    def __init__(self, model):
        self._model = model
        self._bases = model._bases
        self.member = model.member
        self.axes = tuple(hist.axis.Variable(ax.edges()) for ax in model.axes)
        self.kind = "MEAN"

    def values(self, flow=False):
        return self._model.values(flow=flow)

    def variances(self, flow=False):
        return self._model.variances(flow=flow)

    def counts(self, flow=False):
        return self._model.counts(flow=flow)


@pytest.mark.parametrize("ndim", [2, 3])
def test_profile_like_keeps_value_range(tmp_path, ndim):
    maker = _make_profile_2d if ndim == 2 else _make_profile_3d
    raw = maker(10.0)
    range_keys = ("fZmin", "fZmax") if ndim == 2 else ("fTmin", "fTmax")
    raw._members[range_keys[0]] = -1.0
    raw._members[range_keys[1]] = 20.0
    model = _write_and_read(tmp_path, raw, f"model_{ndim}")

    p = _write_and_read(tmp_path, _ProfileLike(model), f"like_{ndim}")
    assert p.member(range_keys[0]) == -1.0
    assert p.member(range_keys[1]) == 20.0
    assert p.values(flow=True).tolist() == model.values(flow=True).tolist()
    assert p.errors(flow=True).tolist() == model.errors(flow=True).tolist()
