# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import uproot
from uproot.behaviors.TBranch import _regularize_branchname
from uproot.interpretation.numerical import AsDtype


def test_asdtype_structured_cache_key_includes_offsets_and_itemsize():
    packed = np.dtype(
        {
            "names": ["a", "b"],
            "formats": ["<i4", "<i4"],
            "offsets": [0, 4],
            "itemsize": 8,
        }
    )
    padded_offset = np.dtype(
        {
            "names": ["a", "b"],
            "formats": ["<i4", "<i4"],
            "offsets": [0, 8],
            "itemsize": 12,
        }
    )
    padded_tail = np.dtype(
        {
            "names": ["a", "b"],
            "formats": ["<i4", "<i4"],
            "offsets": [0, 4],
            "itemsize": 12,
        }
    )
    overlapping = np.dtype(
        {
            "names": ["a", "b"],
            "formats": ["<i4", "<i4"],
            "offsets": [0, 0],
            "itemsize": 8,
        }
    )

    keys = {
        AsDtype(packed).cache_key,
        AsDtype(padded_offset).cache_key,
        AsDtype(padded_tail).cache_key,
        AsDtype(overlapping).cache_key,
    }
    assert len(keys) == 4


def test_asdtype_structured_nested_and_shaped_cache_key():
    inner_packed = np.dtype(
        {
            "names": ["x", "y"],
            "formats": ["<i4", "<i4"],
            "offsets": [0, 4],
            "itemsize": 8,
        }
    )
    inner_padded = np.dtype(
        {
            "names": ["x", "y"],
            "formats": ["<i4", "<i4"],
            "offsets": [0, 8],
            "itemsize": 12,
        }
    )
    outer_packed = np.dtype([("sub", inner_packed)])
    outer_padded = np.dtype([("sub", inner_padded)])
    assert AsDtype(outer_packed).cache_key != AsDtype(outer_padded).cache_key

    shaped_packed = np.dtype((inner_packed, (2,)))
    shaped_padded = np.dtype((inner_padded, (2,)))
    assert AsDtype(shaped_packed).cache_key != AsDtype(shaped_padded).cache_key
    assert AsDtype(shaped_packed).cache_key != AsDtype(inner_packed).cache_key


def test_tbranch_cache_separates_packed_and_padded_structured_asdtype(tmp_path):
    path = tmp_path / "structured.root"
    raw = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int32)
    with uproot.recreate(path) as f:
        f.mktree("t", {"v": raw})

    # Both interpretations span 12 bytes per entry (3 * >i4), differing in offset of 'b'
    packed_tail = AsDtype(
        np.dtype(
            {
                "names": ["a", "b"],
                "formats": [">i4", ">i4"],
                "offsets": [0, 4],
                "itemsize": 12,
            }
        )
    )
    padded_gap = AsDtype(
        np.dtype(
            {
                "names": ["a", "b"],
                "formats": [">i4", ">i4"],
                "offsets": [0, 8],
                "itemsize": 12,
            }
        )
    )

    cache: dict = {}
    with uproot.open(path) as f:
        branch = f["t"]["v"]
        arr_packed = branch.array(packed_tail, library="np", array_cache=cache)
        arr_padded = branch.array(padded_gap, library="np", array_cache=cache)

        assert arr_packed["a"].tolist() == [10, 40]
        assert arr_packed["b"].tolist() == [20, 50]
        assert arr_padded["a"].tolist() == [10, 40]
        assert arr_padded["b"].tolist() == [30, 60]
        assert len(cache) == 2

        # Multiple-interpretation guard must reject two differing structured interpretations
        branchid_interpretation = {branch.cache_key: packed_tail}
        with pytest.raises(
            ValueError, match="a branch cannot be loaded with multiple interpretations"
        ):
            _regularize_branchname(
                f["t"],
                "v",
                branch,
                padded_gap,
                lambda _name, _interp: None,
                {},
                [],
                branchid_interpretation,
                True,
                False,
            )
