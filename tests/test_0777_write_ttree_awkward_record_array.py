# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import awkward as ak
import numpy as np
import pytest

import uproot
from uproot.writing.writable import WritableTree


def _low_level_tree(directory, branch_types):
    tree = WritableTree(
        ("tree",),
        directory.file,
        directory._cascading.add_tree(
            directory.file.sink,
            "tree",
            "",
            branch_types,
            lambda counted: "n" + counted,
            lambda outer, inner: inner if outer == "" else outer + "_" + inner,
            10,
            10.0,
        ),
    )
    directory.file._new_tree(tree)
    return tree


def test_mktree_and_extend_record_array_with_jagged_fields(tmp_path):
    path = tmp_path / "data.root"
    dict_path = tmp_path / "dict.root"
    array1 = ak.Array(
        {
            "a": [[1.1, 2.2, 3.3], [], [4.4, 5.5]],
            "b": [[1.1, 2.2, 3.3], [], [4.4, 5.5]],
            "c": [1, 2, 3],
        }
    )
    array2 = ak.Array(
        {
            "a": [[6.6]],
            "b": [[7.7, 8.8]],
            "c": [4],
        }
    )

    with uproot.recreate(path) as output_file:
        tree = output_file.mktree("tree", array1)
        tree.extend(array2)

    with uproot.recreate(dict_path) as dict_file:
        tree = dict_file.mktree(
            "tree", {"a": array1["a"], "b": array1["b"], "c": array1["c"]}
        )
        tree.extend({"a": array2["a"], "b": array2["b"], "c": array2["c"]})

    with uproot.open(path) as input_file, uproot.open(dict_path) as dict_file:
        read = input_file["tree"]
        ref = dict_file["tree"]
        assert read.keys() == ["na", "a", "nb", "b", "c"] == ref.keys()
        for key in read.keys():
            assert read[key].typename == ref[key].typename
            assert read[key].title == ref[key].title
            left_count = read[key].member("fLeaves")[0].member("fLeafCount")
            right_count = ref[key].member("fLeaves")[0].member("fLeafCount")
            assert (None if left_count is None else left_count.member("fName")) == (
                None if right_count is None else right_count.member("fName")
            )
            assert read[key].array().tolist() == ref[key].array().tolist()


def test_roundtrip_arrays_from_ttree(tmp_path):
    path1 = tmp_path / "first.root"
    path2 = tmp_path / "second.root"
    initial = ak.Array(
        {
            "a": [[1.1, 2.2, 3.3], [], [4.4, 5.5]],
            "b": [[9.9], [8.8, 7.7], []],
            "c": [1, 2, 3],
        }
    )

    with uproot.recreate(path1) as f:
        f.mktree("tree", initial)

    with uproot.open(path1) as f:
        arrays = f["tree"].arrays()

    with uproot.recreate(path2) as f:
        f.mktree("tree", arrays)

    with uproot.open(path2) as f:
        assert f["tree"].keys() == ["na", "a", "nb", "b", "c"]
        assert f["tree"].arrays().tolist() == arrays.tolist()


def test_shared_counter_and_custom_field_name(tmp_path):
    path = tmp_path / "shared.root"
    array1 = ak.Array(
        {
            "a": [[1.0, 2.0], [], [3.0]],
            "b": [[4.0, 5.0], [], [6.0]],
            "c": [10, 20, 30],
        }
    )
    array2 = ak.Array(
        {
            "a": [[7.0, 8.0]],
            "b": [[9.0, 10.0]],
            "c": [40],
        }
    )

    with uproot.recreate(path) as f:
        tree = f.mktree(
            "tree",
            array1,
            counter_name=lambda _counted: "n",
            field_name=lambda outer, inner: (
                f"p_{inner}" if outer == "" else f"{outer}_{inner}"
            ),
        )
        tree.extend(array2)
        tree.extend(
            {
                "p_a": ak.Array([[11.0]]),
                "p_b": ak.Array([[12.0]]),
                "p_c": np.array([50], dtype=np.int64),
            }
        )
        with pytest.raises(ValueError, match="disagree"):
            tree.extend(ak.Array({"a": [[1.0, 2.0]], "b": [[3.0]], "c": [60]}))

    with uproot.open(path) as f:
        assert f["tree"].keys() == ["n", "p_a", "p_b", "p_c"]
        assert f["tree/n"].array().tolist() == [2, 0, 1, 2, 1]
        assert f["tree/p_a"].array().tolist() == [
            [1.0, 2.0],
            [],
            [3.0],
            [7.0, 8.0],
            [11.0],
        ]
        assert f["tree/p_b"].array().tolist() == [
            [4.0, 5.0],
            [],
            [6.0],
            [9.0, 10.0],
            [12.0],
        ]
        assert f["tree/p_c"].array().tolist() == [10, 20, 30, 40, 50]


def test_nested_records_strings_regular_and_empty(tmp_path):
    path = tmp_path / "nested.root"
    array1 = ak.Array(
        {
            "mu": ak.zip(
                {
                    "pt": [[1.0, 2.0], []],
                    "eta": [[0.1, 0.2], []],
                }
            ),
            "met": ak.zip(
                {
                    "pt": [10.0, 20.0],
                    "phi": [0.5, -0.5],
                }
            ),
            "label": ["sig", "bkg"],
            "vec": ak.to_regular(ak.Array([[1.0, 2.0], [3.0, 4.0]]), axis=1),
            "vals": [[5.0], [6.0, 7.0]],
        }
    )

    with uproot.recreate(path) as f:
        tree = f.mktree("tree", array1[:0])
        tree.extend(array1)

    with uproot.open(path) as f:
        read = f["tree"]
        assert read.keys() == [
            "nmu",
            "mu_pt",
            "mu_eta",
            "met_pt",
            "met_phi",
            "label",
            "vec",
            "nvals",
            "vals",
        ]
        assert read["mu_pt"].array().tolist() == [[1.0, 2.0], []]
        assert read["mu_eta"].array().tolist() == [[0.1, 0.2], []]
        assert read["met_pt"].array().tolist() == [10.0, 20.0]
        assert read["met_phi"].array().tolist() == [0.5, -0.5]
        assert read["label"].array().tolist() == ["sig", "bkg"]
        assert read["vec"].array().tolist() == [[1.0, 2.0], [3.0, 4.0]]
        assert read["vals"].array().tolist() == [[5.0], [6.0, 7.0]]


def test_extend_dict_tree_and_updated_tree_with_record_array(tmp_path):
    path = tmp_path / "update.root"
    batch1 = {
        "a": ak.Array([[1.0, 2.0], []]),
        "c": np.array([10, 20], dtype=np.int64),
    }
    batch2 = ak.Array({"a": [[3.0]], "c": [30]})
    batch3 = ak.Array({"a": [[4.0, 5.0, 6.0]], "c": [40]})

    with uproot.recreate(path) as f:
        tree = f.mktree("tree", batch1)
        tree.extend(batch2)

    with uproot.update(path) as f:
        f["tree"].extend(batch3)

    with uproot.open(path) as f:
        assert f["tree/na"].array().tolist() == [2, 0, 1, 3]
        assert f["tree/a"].array().tolist() == [[1.0, 2.0], [], [3.0], [4.0, 5.0, 6.0]]
        assert f["tree/c"].array().tolist() == [10, 20, 30, 40]


def test_tuple_record_array_and_unnamed_record_type(tmp_path):
    path1 = tmp_path / "tuple.root"
    array = ak.Array([([1.1, 2.2], 1), ([], 2)])
    with uproot.recreate(path1) as f:
        f.mktree("tree", array)

    with uproot.open(path1) as f:
        assert f["tree"].keys() == ["n0", "0", "1"]
        assert f["tree/0"].array().tolist() == [[1.1, 2.2], []]
        assert f["tree/1"].array().tolist() == [1, 2]

    path2 = tmp_path / "unnamed.root"
    record_type = ak.types.RecordType(
        [
            ak.types.ListType(ak.types.NumpyType("float64")),
            ak.types.NumpyType("int64"),
        ],
        None,
    )
    with uproot.recreate(path2) as f:
        tree = _low_level_tree(f, {"": record_type})
        tree.extend(array)

    with uproot.open(path2) as f:
        assert f["tree"].keys() == ["n0", "0", "1"]
        assert f["tree/0"].array().tolist() == [[1.1, 2.2], []]
        assert f["tree/1"].array().tolist() == [1, 2]


def test_accept_new_fields_after_mktree_with_record_array(tmp_path):
    path = tmp_path / "new_fields.root"
    with uproot.recreate(path) as f:
        tree = f.mktree("tree", ak.Array({"a": [[1.0], []], "c": [1, 2]}))
        tree.extend(
            {
                "a": ak.Array([[2.0, 3.0]]),
                "c": np.array([3], dtype=np.int64),
                "d": np.array([9.5], dtype=np.float64),
            },
            accept_new_fields=True,
        )

    with uproot.open(path) as f:
        assert f["tree"].keys() == ["na", "a", "c", "d"]
        assert f["tree/d"].array().tolist() == [0.0, 0.0, 9.5]


def test_empty_unsupported_extra_and_named_record_errors(tmp_path):
    with uproot.recreate(tmp_path / "err.root") as f:
        with pytest.raises(ValueError, match="must have at least one branch"):
            f.mktree("empty", ak.Array([{}, {}]))

        with pytest.raises(TypeError, match="cannot write Awkward Array type"):
            f.mktree("deep", ak.Array({"a": [[[1, 2]], [[]]], "c": [1, 2]}))

        with pytest.raises(TypeError, match="fields of a record must be NumPy types"):
            _low_level_tree(f, {"rec": "{x: var * int32}"})

        tree = f.mktree("tree", ak.Array({"a": [[1.0], []], "c": [1, 2]}))
        with pytest.raises(
            ValueError, match="do not correspond to any branch: 'extra'"
        ):
            tree.extend(
                {
                    "": ak.Array({"a": [[2.0]], "c": [3]}),
                    "extra": np.array([9], dtype=np.int64),
                }
            )


def test_jagged_top_level_record_keeps_single_counter(tmp_path):
    path = tmp_path / "jagged_record.root"
    arr = ak.Array([[{"x": 1, "y": 1.1}, {"x": 2, "y": 2.2}], []])
    with uproot.recreate(path) as f:
        tree = f.mktree("tree", arr)
        tree.extend(arr)

    with uproot.open(path) as f:
        assert f["tree"].keys() == ["n", "x", "y"]
        assert f["tree/n"].array().tolist() == [2, 0, 2, 0]
        assert f["tree/x"].array().tolist() == [[1, 2], [], [1, 2], []]
        assert f["tree/y"].array().tolist() == [[1.1, 2.2], [], [1.1, 2.2], []]


def test_assignment_still_writes_rntuple(tmp_path):
    path = tmp_path / "rntuple.root"
    arr = ak.Array(
        {
            "a": [[1.1, 2.2], [], [3.3]],
            "c": [1, 2, 3],
        }
    )
    with uproot.recreate(path) as f:
        f["tree"] = arr

    with uproot.open(path) as f:
        assert f["tree"].classname == "ROOT::RNTuple"
        assert f["tree"].arrays().tolist() == arr.tolist()


def test_empty_string_field_and_wrapped_key_mismatch(tmp_path):
    path = tmp_path / "empty_key.root"
    arr = ak.Array({"": [1, 2], "a": [3, 4]})
    with uproot.recreate(path) as f:
        tree = f.mktree("tree", arr)
        tree.extend({"": ak.Array([5, 6]), "a": ak.Array([7, 8])})
        with pytest.raises(ValueError, match="missing 'na'"):
            f.mktree("other", ak.Array({"a": [[1.0], []], "c": [1, 2]})).extend(
                {"": ak.Array({"x": [1]})}
            )

    with uproot.open(path) as f:
        assert f["tree"][""].array().tolist() == [1, 2, 5, 6]
        assert f["tree"]["a"].array().tolist() == [3, 4, 7, 8]


def test_indexed_sliced_and_all_empty_jagged_fields(tmp_path):
    path = tmp_path / "indexed.root"
    base = ak.Array(
        {
            "a": [[1.0, 2.0], [], [3.0, 4.0, 5.0]],
            "b": [[], [], []],
            "c": [10, 20, 30],
        }
    )
    with uproot.recreate(path) as f:
        tree = f.mktree("tree", base[1:])
        tree.extend(base[[2, 0]])
        tree.extend(ak.zip({"a": [[6.0]], "b": [[7.5, 8.5]], "c": [40]}, depth_limit=1))

    with uproot.open(path) as f:
        assert f["tree/b"].typename == "double[]"
        assert f["tree/a"].array().tolist() == [
            [],
            [3.0, 4.0, 5.0],
            [3.0, 4.0, 5.0],
            [1.0, 2.0],
            [6.0],
        ]
        assert f["tree/b"].array().tolist() == [[], [], [], [], [7.5, 8.5]]
        assert f["tree/c"].array().tolist() == [20, 30, 30, 10, 40]


def test_root_reads_written_record_array_tree(tmp_path):
    ROOT = pytest.importorskip("ROOT")
    path = tmp_path / "root_check.root"
    arr = ak.Array(
        {
            "a": [[1.1, 2.2, 3.3], [], [4.4, 5.5]],
            "b": [[9.9], [8.8, 7.7], []],
            "c": [1, 2, 3],
        }
    )
    with uproot.recreate(path) as f:
        f.mktree("tree", arr)

    root_file = ROOT.TFile.Open(str(path))
    try:
        tree = root_file.Get("tree")
        assert [entry.na for entry in tree] == [3, 0, 2]
        assert [list(entry.a) for entry in tree] == [[1.1, 2.2, 3.3], [], [4.4, 5.5]]
        assert [entry.nb for entry in tree] == [1, 2, 0]
        assert [list(entry.b) for entry in tree] == [[9.9], [8.8, 7.7], []]
        assert [entry.c for entry in tree] == [1, 2, 3]
    finally:
        root_file.Close()
