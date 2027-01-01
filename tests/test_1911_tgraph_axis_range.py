# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import uproot


@pytest.mark.parametrize(("dtype", "limit"), [(np.int8, 100), (np.float32, 3e38)])
def test_tgraph_y_range(tmp_path, dtype, limit):
    y = np.array([-limit, limit], dtype=dtype)
    path = tmp_path / "graph.root"
    with uproot.recreate(path) as file:
        file["graph"] = uproot.as_TGraph({"x": [0, 1], "y": y})

    with uproot.open(path) as file:
        graph = file["graph"]
        assert graph.member("fMinimum") == pytest.approx(-1.2 * limit)
        assert graph.member("fMaximum") == pytest.approx(1.2 * limit)
