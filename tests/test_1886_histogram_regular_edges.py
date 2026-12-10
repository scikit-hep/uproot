# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import uproot

# variable edges that numpy.allclose's default tolerances took as regular: the
# absolute 1e-08 covers a whole nanosecond-scale axis, and the relative 1e-05
# of 1.7e9 is wider than a bin of an axis in Unix time
VARIABLE = {
    "nanoseconds": np.array([0.0, 1e-9, 5e-9, 6e-9]),
    "unix-time": np.array([1.7e9, 1.7e9 + 3600, 1.7e9 + 4000, 1.7e9 + 10800]),
}
REGULAR = {
    "nanoseconds": np.linspace(0.0, 6e-9, 4),
    "unix-time": np.linspace(1.7e9, 1.7e9 + 10800, 4),
}


def roundtrip(tmp_path, obj):
    with uproot.recreate(tmp_path / "out.root") as f:
        f["h"] = obj
    with uproot.open(tmp_path / "out.root") as f:
        return f["h"]


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("scale", sorted(VARIABLE))
def test_variable_edges_are_kept(tmp_path, scale, ndim):
    edges = VARIABLE[scale]
    entries = np.ones((len(edges) - 1,) + (1,) * (ndim - 1))
    other_edges = [np.array([0.0, 1.0])] * (ndim - 1)
    h = roundtrip(tmp_path, (entries, edges, *other_edges))

    assert len(h.axis(0).member("fXbins")) == len(edges)
    assert h.axis(0).edges().tolist() == edges.tolist()


@pytest.mark.parametrize("scale", sorted(REGULAR))
def test_regular_edges_are_still_regular(tmp_path, scale):
    edges = REGULAR[scale]
    h = roundtrip(tmp_path, (np.ones(len(edges) - 1), edges))

    assert len(h.axis().member("fXbins")) == 0
    assert h.axis().edges().tolist() == edges.tolist()


def test_float32_histogram_edges_are_still_regular(tmp_path):
    # float32 data with a range gives edges up to ~2 ulps off numpy.linspace
    data = np.random.default_rng(0).uniform(-1e-3, 1e-3, 500).astype(np.float32)
    entries, edges = np.histogram(data, bins=10000, range=(-1e-3, 1e-3))
    h = roundtrip(tmp_path, (entries, edges))

    assert len(h.axis().member("fXbins")) == 0


def test_plottable_histogram_axis():
    # axes of PlottableHistograms that are not boost-histograms
    fXbins_maybe_regular = uproot.writing.identify._fXbins_maybe_regular
    for edges in VARIABLE.values():
        assert list(fXbins_maybe_regular(None, edges, None)) == edges.tolist()
    for edges in REGULAR.values():
        assert len(fXbins_maybe_regular(None, edges, None)) == 0
    assert len(fXbins_maybe_regular(None, np.array([1.0]), None)) == 0
