# BSD 3-Clause License; see https://github.com/scikit-hep/uproot5/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import uproot

hist = pytest.importorskip("hist")


def _write_and_read(tmp_path, obj, name="p"):
    path = tmp_path / f"{name}.root"
    with uproot.recreate(path) as f:
        f[name] = obj
    with uproot.open(path) as f:
        return f[name]


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([1.0, 2.0, 1.5], 4.5**2 / (1.0 + 4.0 + 2.25)),
        ([-1.0, -2.0, -0.5], (-3.5) ** 2 / (1.0 + 4.0 + 0.25)),
        ([3.0, 3.0, 3.0], 3.0),
        ([-2.5, -2.5, -2.5], 3.0),
        ([1.5, -1.5], 0.0),
    ],
    ids=["positive", "negative", "uniform_pos", "uniform_neg", "cancelling_bins"],
)
def test_weighted_profile_fentries_ndim(tmp_path, ndim, weights, expected):
    axes = [hist.axis.Regular(4, 0.0, 4.0) for _ in range(ndim)]
    h = hist.Hist(*axes, storage=hist.storage.WeightedMean())
    coords = tuple([0.5, 1.5, 2.5][: len(weights)] for _ in range(ndim))
    samples = [2.0, 4.0, 1.0][: len(weights)]
    h.fill(*coords, sample=samples, weight=weights)

    p = _write_and_read(tmp_path, h, f"p_{ndim}")
    assert p.member("fEntries") >= 0.0
    assert p.member("fEntries") == pytest.approx(expected)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("zero_fill", [False, True], ids=["empty", "zero_weights"])
def test_weighted_profile_empty_and_zero_weight(tmp_path, ndim, zero_fill):
    axes = [hist.axis.Regular(3, 0.0, 3.0) for _ in range(ndim)]
    h = hist.Hist(*axes, storage=hist.storage.WeightedMean())
    if zero_fill:
        coords = tuple([0.5, 1.5] for _ in range(ndim))
        h.fill(*coords, sample=[10.0, 20.0], weight=[0.0, 0.0])
        with pytest.warns(UserWarning, match="weights that sum to zero"):
            p = _write_and_read(tmp_path, h, f"empty_{ndim}_{zero_fill}")
    else:
        p = _write_and_read(tmp_path, h, f"empty_{ndim}_{zero_fill}")
    assert p.member("fEntries") == 0.0


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_weighted_profile_flow_bins_included(tmp_path, ndim):
    axes = [hist.axis.Regular(3, 0.0, 3.0) for _ in range(ndim)]
    h = hist.Hist(*axes, storage=hist.storage.WeightedMean())
    in_range = tuple([0.5] for _ in range(ndim))
    underflow = tuple([-1.0] for _ in range(ndim))
    overflow = tuple([5.0] for _ in range(ndim))

    h.fill(*in_range, sample=[10.0], weight=[2.0])
    h.fill(*underflow, sample=[20.0], weight=[1.0])
    h.fill(*overflow, sample=[30.0], weight=[3.0])

    p = _write_and_read(tmp_path, h, f"flow_{ndim}")
    total_sumw = 2.0 + 1.0 + 3.0
    total_sumw2 = 4.0 + 1.0 + 9.0
    assert p.member("fEntries") == pytest.approx(total_sumw**2 / total_sumw2)
    assert p.member("fTsumw") == pytest.approx(2.0)
    assert p.member("fTsumw2") == pytest.approx(4.0)


def test_weighted_profile_zero_sum_and_lost_bins(tmp_path):
    h_zero = hist.Hist(
        hist.axis.Regular(2, 0.0, 2.0), storage=hist.storage.WeightedMean()
    )
    h_zero.fill([0.5, 0.5], sample=[10.0, 20.0], weight=[1.0, -1.0])
    with pytest.warns(UserWarning, match="weights that sum to zero"):
        p_zero = _write_and_read(tmp_path, h_zero, "zero_bin")
    assert p_zero.member("fEntries") == 0.0

    h_mixed = hist.Hist(
        hist.axis.Regular(2, 0.0, 2.0), storage=hist.storage.WeightedMean()
    )
    h_mixed.fill([0.5, 0.5, 1.5], sample=[10.0, 20.0, 5.0], weight=[1.0, -1.0, 2.0])
    with pytest.warns(UserWarning, match="weights that sum to zero"):
        p_mixed = _write_and_read(tmp_path, h_mixed, "mixed_bin")
    assert p_mixed.member("fEntries") == pytest.approx(2.0**2 / (1.0 + 1.0 + 4.0))

    h_lost = hist.Hist(
        hist.axis.Regular(2, 0.0, 2.0), storage=hist.storage.WeightedMean()
    )
    h_lost.fill([0.5, 0.5, 0.5], sample=[10.0, 20.0, 30.0], weight=[1.0, -1.0, 0.5])
    with pytest.warns(UserWarning, match="undefined \\(NaN or infinite\\) mean"):
        p_lost = _write_and_read(tmp_path, h_lost, "lost_bin")
    assert p_lost.member("fEntries") == 0.0


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_weighted_profile_metadata_fentries_override_and_stale(tmp_path, ndim):
    axes = [hist.axis.Regular(3, 0.0, 3.0) for _ in range(ndim)]
    h = hist.Hist(*axes, storage=hist.storage.WeightedMean())
    coords = tuple([0.5, 1.5, 2.5] for _ in range(ndim))
    h.fill(*coords, sample=[2.0, 4.0, 1.0], weight=[-1.0, -2.0, -0.5])
    h.metadata = {"fEntries": 3}

    p = _write_and_read(tmp_path, h, f"meta_{ndim}")
    assert p.member("fEntries") == 3

    rt = p.to_hist()
    p_same = _write_and_read(tmp_path, rt, f"meta_same_{ndim}")
    assert p_same.member("fEntries") == 3

    rt.fill(*(tuple([0.5] for _ in range(ndim))), sample=[5.0], weight=[-1.5])
    p_stale = _write_and_read(tmp_path, rt, f"meta_stale_{ndim}")
    total_w = -1.0 - 2.0 - 0.5 - 1.5
    total_w2 = np.sum(np.array([-1.0, -2.0, -0.5, -1.5]) ** 2)
    assert p_stale.member("fEntries") == pytest.approx(total_w**2 / total_w2)
