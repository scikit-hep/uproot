# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import numpy
import pytest

import uproot
from uproot.language.python import PythonLanguage


@pytest.fixture
def tree(tmp_path):
    filename = tmp_path / "getter.root"
    with uproot.recreate(filename) as file:
        file.mktree("tree", {"x": numpy.float64, "P3.Px": numpy.float64})
        file["tree"].extend(
            {"x": numpy.array([1.0, 2.0, 3.0]), "P3.Px": numpy.array([4.0, 5.0, 6.0])}
        )
    with uproot.open(filename) as file:
        yield file["tree"]


@pytest.mark.parametrize("getter", ["get", "fetch"])
@pytest.mark.parametrize(
    "expression, expected",
    [
        ("x * 2", [2.0, 4.0, 6.0]),
        ("P3.Px * 2", [8.0, 10.0, 12.0]),
        ("sqrt(x**2) + P3.Px", [5.0, 7.0, 9.0]),
        ("twice", [2.0, 4.0, 6.0]),
    ],
)
def test_bare_names(tree, getter, expression, expected):
    result = tree.arrays(
        expression,
        aliases={"twice": "x * 2"},
        language=PythonLanguage(getter=getter),
        library="np",
    )
    assert result[expression].tolist() == expected


def test_bare_name_in_cut(tree):
    result = tree.arrays(
        "x", cut="P3.Px > 4", language=PythonLanguage(getter="fetch"), library="np"
    )
    assert result["x"].tolist() == [2.0, 3.0]
