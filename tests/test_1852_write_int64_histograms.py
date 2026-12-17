# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import uproot


def write(tmp_path, obj):
    path = tmp_path / "out.root"
    with uproot.recreate(path) as fout:
        fout["h"] = obj
    return path


def root_hist(path):
    ROOT = pytest.importorskip("ROOT")
    root_file = ROOT.TFile.Open(str(path))
    hist = root_file.Get("h")
    hist.SetDirectory(0)
    root_file.Close()
    return hist


def integer_storage_hist(storage, ndim):
    hist = pytest.importorskip("hist")
    axes = [hist.axis.Regular(3, 0, 3, name=name) for name in "xyz"[:ndim]]
    h = hist.Hist(*axes, storage=getattr(hist.storage, storage)())
    h.fill(*([[0, 1, 1, 2]] * ndim))
    # Int64 storage is signed, and can hold more than a 32-bit TH*I
    h[(0,) * ndim] = -5
    h[(2,) * ndim] = 2**40
    return h


integer_storages = pytest.mark.parametrize("storage", ["Int64", "AtomicInt64"])
dimensions = pytest.mark.parametrize("ndim", [1, 2, 3])


@integer_storages
@dimensions
def test_write_integer_storage(tmp_path, storage, ndim):
    h = integer_storage_hist(storage, ndim)
    path = write(tmp_path, h)
    with uproot.open(path) as fin:
        h_read = fin["h"]
        assert h_read.classname == f"TH{ndim}L"
        assert h_read.values().dtype == np.dtype(np.int64)
        assert h_read.values().tolist() == h.values().tolist()


@integer_storages
@dimensions
def test_write_integer_storage_read_by_root(tmp_path, storage, ndim):
    root = root_hist(write(tmp_path, integer_storage_hist(storage, ndim)))
    assert root.ClassName() == f"TH{ndim}L"
    assert root.GetBinContent(*([1] * ndim)) == -5
    assert root.GetBinContent(*([2] * ndim)) == 2
    assert root.GetBinContent(*([3] * ndim)) == 2**40


class _Axis:
    def __init__(self, edges):
        self.edges = np.asarray(edges, dtype=np.float64)

    def __len__(self):
        return len(self.edges) - 1


class _Histogram:
    kind = "COUNT"

    def __init__(self, values):
        self._values = values
        self.axes = (_Axis(np.arange(len(values) + 1)),)

    def values(self):
        return self._values

    def variances(self):
        return None

    def counts(self):
        return self._values


plottable_dtypes = pytest.mark.parametrize(
    ("dtype", "classname"),
    [
        (np.int8, "TH1C"),
        (np.int16, "TH1S"),
        (np.int32, "TH1I"),
        (np.int64, "TH1L"),
        (np.float32, "TH1F"),
        (np.float64, "TH1D"),
        # unsigned integers become the next larger signed type
        (np.uint8, "TH1S"),
        (np.uint16, "TH1I"),
        (np.uint32, "TH1L"),
        (np.uint64, "TH1L"),
    ],
)


def plottable_values(dtype):
    if np.dtype(dtype).kind == "f":
        largest = 3
    elif dtype == np.uint64:
        largest = 2**63 - 1
    else:
        largest = int(np.iinfo(dtype).max)
    return np.array([1, 2, largest], dtype=dtype)


@plottable_dtypes
def test_write_plottable_histogram_dtypes(tmp_path, dtype, classname):
    values = plottable_values(dtype)
    with uproot.open(write(tmp_path, _Histogram(values))) as fin:
        assert fin["h"].classname == classname
        assert fin["h"].values().tolist() == values.tolist()


@plottable_dtypes
def test_write_plottable_histogram_dtypes_read_by_root(tmp_path, dtype, classname):
    values = plottable_values(dtype)
    root = root_hist(write(tmp_path, _Histogram(values)))
    assert root.ClassName() == classname
    assert [root.GetBinContent(i) for i in range(1, 4)] == values.astype(float).tolist()


def test_write_uint64_above_int64(tmp_path):
    h = _Histogram(np.array([1, 2**63], dtype=np.uint64))
    with pytest.raises(ValueError, match="convert them to float64"):
        write(tmp_path, h)


def test_write_complex_contents(tmp_path):
    h = _Histogram(np.array([1 + 2j, 3 + 4j]))
    with pytest.raises(ValueError, match="signed integer or floating-point type"):
        write(tmp_path, h)
