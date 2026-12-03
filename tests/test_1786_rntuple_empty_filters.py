# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import pytest

import uproot


@pytest.fixture
def file(tmp_path):
    path = tmp_path / "empty-filter.root"
    with uproot.recreate(path) as output:
        output.mkrntuple(
            "ntuple",
            {"top": [1, 2], "struct": [{"field": 1}, {"field": 2}]},
        )
        output.mkrntuple("no_fields", {})
    with uproot.open(path) as source:
        yield source


def test_empty_filter_raises(file):
    match = "^no fields matched the given filters: filter_name='nope'$"
    with pytest.raises(ValueError, match=match):
        file["ntuple"].arrays(filter_name="nope")
    with pytest.raises(ValueError, match=match):
        next(file["ntuple"].iterate(filter_name="nope", step_size=1))
    with pytest.raises(ValueError, match=match):
        file["ntuple"].num_entries_for("1 kB", filter_name="nope")
    with pytest.raises(ValueError, match=match):
        file["ntuple"]["struct"].arrays(filter_name="nope")


def test_filter_on_leaf_field(file):
    leaf = file["ntuple"]["top"]
    assert leaf.arrays(filter_name="*").tolist() == [{"top": 1}, {"top": 2}]


def test_num_entries_for_without_fields(file):
    assert file["no_fields"].num_entries_for("1 kB") is None
    assert file["no_fields"].num_entries_for("1 kB", filter_name="nope") is None
