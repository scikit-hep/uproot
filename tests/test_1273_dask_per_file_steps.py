# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import awkward as ak
import numpy as np
import pytest

import uproot

dask = pytest.importorskip("dask")
dask_awkward = pytest.importorskip("dask_awkward")


def _write_tree(path, data):
    with uproot.recreate(path) as f:
        f["t"] = data


@pytest.mark.parametrize("library", ["ak", "np"])
@pytest.mark.parametrize(
    ("steps_per_file", "expected_chunks"),
    [
        (1, (2, 10)),
        (2, (1, 1, 5, 5)),
        (3, (1, 1, 4, 4, 2)),
    ],
)
def test_heterogeneous_file_sizes_steps_per_file(
    tmp_path, library, steps_per_file, expected_chunks
):
    f1 = tmp_path / "small.root"
    f2 = tmp_path / "large.root"
    _write_tree(f1, {"x": np.arange(2, dtype=np.int64)})
    _write_tree(f2, {"x": np.arange(2, 12, dtype=np.int64)})

    files = {f1: "t", f2: "t"}
    lazy = uproot.dask(files, steps_per_file=steps_per_file, library=library)

    if library == "ak":
        assert lazy.npartitions == len(expected_chunks)
        expected_divisions = (0, *np.cumsum(expected_chunks).tolist())
        assert lazy.divisions == expected_divisions
        result = lazy.compute(scheduler="synchronous")
        assert ak.to_list(result.x) == list(range(12))
    else:
        assert lazy["x"].chunks == (expected_chunks,)
        result = dask.compute(lazy, scheduler="synchronous")[0]
        assert result["x"].tolist() == list(range(12))


@pytest.mark.parametrize("library", ["ak", "np"])
def test_heterogeneous_jagged_memory_step_size_not_averaged(tmp_path, library):
    f_light = tmp_path / "light.root"
    f_heavy = tmp_path / "heavy.root"

    light_jagged = ak.Array([[float(i)] for i in range(40)])
    heavy_jagged = ak.Array(
        [np.full(500, float(i), dtype=np.float64).tolist() for i in range(40)]
    )
    _write_tree(f_light, {"j": light_jagged})
    _write_tree(f_heavy, {"j": heavy_jagged})

    step_size = "16 KB"
    single_light = uproot.dask({f_light: "t"}, step_size=step_size, library=library)
    single_heavy = uproot.dask({f_heavy: "t"}, step_size=step_size, library=library)
    combined = uproot.dask(
        {f_light: "t", f_heavy: "t"}, step_size=step_size, library=library
    )

    if library == "ak":
        assert single_heavy.npartitions > single_light.npartitions
        assert combined.npartitions == (
            single_light.npartitions + single_heavy.npartitions
        )
        light_sizes = np.diff(single_light.divisions).tolist()
        heavy_sizes = np.diff(single_heavy.divisions).tolist()
        assert np.diff(combined.divisions).tolist() == light_sizes + heavy_sizes

        expected = uproot.concatenate({f_light: "t", f_heavy: "t"}, library="ak")
        assert ak.array_equal(combined.compute(scheduler="synchronous"), expected)
    else:
        assert single_heavy["j"].numblocks[0] > single_light["j"].numblocks[0]
        assert combined["j"].chunks == (
            single_light["j"].chunks[0] + single_heavy["j"].chunks[0],
        )
        expected = uproot.concatenate({f_light: "t", f_heavy: "t"}, library="np")
        got = dask.compute(combined, scheduler="synchronous")[0]
        assert [row.tolist() for row in got["j"]] == [
            row.tolist() for row in expected["j"]
        ]


@pytest.mark.parametrize("library", ["ak", "np"])
def test_empty_and_nonempty_file_steps_per_file(tmp_path, library):
    f_empty = tmp_path / "empty.root"
    f_data = tmp_path / "data.root"
    _write_tree(f_empty, {"x": np.array([], dtype=np.int64)})
    _write_tree(f_data, {"x": np.arange(10, dtype=np.int64)})

    lazy = uproot.dask({f_empty: "t", f_data: "t"}, steps_per_file=2, library=library)

    if library == "ak":
        assert lazy.npartitions == 2
        assert lazy.divisions == (0, 5, 10)
        assert ak.to_list(lazy.compute(scheduler="synchronous").x) == list(range(10))
    else:
        assert lazy["x"].chunks == ((5, 5),)
        assert dask.compute(lazy, scheduler="synchronous")[0]["x"].tolist() == list(
            range(10)
        )
