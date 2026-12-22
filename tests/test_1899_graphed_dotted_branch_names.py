# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE
from __future__ import annotations

import numpy as np
import pytest

import uproot

graphed = pytest.importorskip("graphed")


def test_dotted_branch_name(tmp_path):
    path = tmp_path / "dotted.root"
    with uproot.recreate(path) as file:
        file.mktree("events", {"P3.Px": "float64", "y": "int64"})
        file["events"].extend({"P3.Px": np.arange(5.0), "y": np.arange(5)})
    events = uproot.graphed(f"{path}:events")
    selected = events["P3.Px"]

    assert uproot._graphed.necessary_columns(selected) == {
        "events": frozenset({"P3.Px"})
    }
    assert uproot.graphed_head(selected, 3).tolist() == [0.0, 1.0, 2.0]
