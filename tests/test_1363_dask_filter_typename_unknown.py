# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

import awkward
import pytest
import skhep_testdata

import uproot

pytest.importorskip("dask")
pytest.importorskip("dask.array")
pytest.importorskip("dask_awkward")


@pytest.mark.parametrize("open_files", [True, False])
def test_dask_filter_typename_skips_unknown_in_asgrouped(open_files):
    """uproot.dask with filter_typename excluding 'unknown' must match eager arrays."""
    path = skhep_testdata.data_path("uproot-issue-951.root")
    with uproot.open(path + ":CollectionTree") as tree:
        eager = tree.arrays(
            filter_name="xTrigDecisionAux*",
            filter_typename=lambda x: x != "unknown",
        )

    lazy = uproot.dask(
        path + ":CollectionTree",
        filter_name="xTrigDecisionAux*",
        filter_typename=lambda x: x != "unknown",
        open_files=open_files,
    )
    assert lazy.fields == eager.fields
    assert awkward.array_equal(eager, lazy.compute())
    assert "xTrigDecisionAux." not in lazy.fields


def test_dask_filter_typename_multiple_asgrouped_with_unknown():
    """uproot.dask matches eager arrays across AsGrouped branches containing unknown leaves."""
    path = skhep_testdata.data_path("uproot-issue-951.root")
    patterns = [
        "xTrigDecisionAux*",
        "AntiKt10TruthSoftDropBeta100Zcut10JetsAux*",
        "AntiKt4TruthDressedWZJetsAux*",
    ]
    with uproot.open(path + ":CollectionTree") as tree:
        eager = tree.arrays(
            filter_name=patterns,
            filter_typename=lambda x: x != "unknown",
        )

    lazy = uproot.dask(
        path + ":CollectionTree",
        filter_name=patterns,
        filter_typename=lambda x: x != "unknown",
    )
    assert "xTrigDecisionAux." not in lazy.fields
    assert "AntiKt10TruthSoftDropBeta100Zcut10JetsAux." not in lazy.fields
    assert "AntiKt4TruthDressedWZJetsAux." not in lazy.fields
    assert lazy.fields == eager.fields
    assert awkward.array_equal(eager, lazy.compute())


def test_normalize_grouped_keys_drops_nested_asgrouped_with_unknown():
    """Nested AsGrouped parents with an UnknownInterpretation descendant are dropped."""
    unknown = uproot.interpretation.identify.UnknownInterpretation("test", None, "fake")
    grouped_cls = uproot.interpretation.grouped.AsGrouped

    class _Leaf:
        def __init__(self, interp):
            self.interpretation = interp

    class _Group:
        def __init__(self, children, grouped_children):
            self._children = children
            self.interpretation = grouped_cls(
                None,
                {
                    name: child.interpretation
                    for name, child in grouped_children.items()
                },
            )

        def __getitem__(self, key):
            return self._children[key]

        def keys(self, recursive=True, full_paths=False):
            return list(self._children)

    leaf_ok = _Leaf(uproot.interpretation.numerical.AsDtype("i4"))
    leaf_bad = _Leaf(unknown)
    inner_group = _Group(
        {"_intMap.first": leaf_bad, "_intMap.second": leaf_ok},
        {"_intMap.first": leaf_bad, "_intMap.second": leaf_ok},
    )
    outer_group = _Group(
        {"_intMap": inner_group, "_intMap.second": leaf_ok},
        {"_intMap": inner_group},
    )
    tree = {
        "PARAMETERS": outer_group,
        "_intMap": inner_group,
        "_intMap.second": leaf_ok,
    }

    normalized = uproot._dask._normalize_grouped_keys(
        tree, ["PARAMETERS", "_intMap", "_intMap.second"], full_paths=False
    )
    assert normalized == ["_intMap.second"]
