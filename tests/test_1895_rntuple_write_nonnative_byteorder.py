# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import sys

import awkward as ak
import numpy as np
import pytest

import uproot

# the byte order that is not this machine's
SWAPPED = ">" if sys.byteorder == "little" else "<"


def _write(path, data):
    with uproot.recreate(path) as file:
        file["ntuple"] = data
    with uproot.open(path) as file:
        assert file["ntuple"].classname == "ROOT::RNTuple"
        return file["ntuple"].arrays()


@pytest.mark.parametrize("dtype", ["i2", "u4", "i8", "f4", "f8"])
def test_dict_of_arrays(tmp_path, dtype):
    swapped = np.array([1, 2, 300], dtype=SWAPPED + dtype)
    out = _write(tmp_path / "out.root", {"x": swapped, "y": np.arange(3)})

    assert out["x"].tolist() == [1, 2, 300]
    assert out["x"].type.content == ak.types.NumpyType(np.dtype(dtype).name)
    assert out["y"].tolist() == [0, 1, 2]


def test_multidimensional_array(tmp_path):
    swapped = np.arange(6, dtype=SWAPPED + "i4").reshape(3, 2)
    out = _write(tmp_path / "out.root", {"x": swapped})

    assert out["x"].tolist() == [[0, 1], [2, 3], [4, 5]]


def test_structured_array(tmp_path):
    swapped = np.array(
        [(1, 1.5), (2, 2.5)], dtype=[("a", SWAPPED + "i4"), ("b", SWAPPED + "f8")]
    )
    out = _write(tmp_path / "out.root", swapped)

    assert out.tolist() == [{"a": 1, "b": 1.5}, {"a": 2, "b": 2.5}]


def test_dataframe(tmp_path):
    pandas = pytest.importorskip("pandas")

    frame = pandas.DataFrame({"x": np.array([1.5, 2.5], dtype=SWAPPED + "f8")})
    out = _write(tmp_path / "out.root", frame)

    assert out["x"].tolist() == [1.5, 2.5]


def test_extend(tmp_path):
    path = tmp_path / "out.root"
    with uproot.recreate(path) as file:
        ntuple = file.mkrntuple("ntuple", {"x": SWAPPED + "i4"})
        ntuple.extend({"x": np.array([1, 2], dtype=SWAPPED + "i4")})
        ntuple.extend({"x": np.array([3], dtype="i4")})

    with uproot.open(path) as file:
        assert file["ntuple"]["x"].array().tolist() == [1, 2, 3]
