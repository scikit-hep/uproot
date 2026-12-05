# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import sys

import pytest

import uproot


@pytest.mark.skipif(
    sys.platform == "win32", reason="Colons are not valid in Windows filenames"
)
@pytest.mark.parametrize("mode", ["create", "recreate", "update"])
@pytest.mark.parametrize("path_type", ["str", "path", "url"])
@pytest.mark.parametrize("in_directory", [False, True])
def test_literal_local_write_paths(tmp_path, mode, path_type, in_directory):
    path = (
        tmp_path / "part::directory" / "output.root"
        if in_directory
        else tmp_path / "part::output.root"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = tmp_path / "part"
    prefix.write_bytes(b"unrelated prefix file")

    if mode != "create":
        # Seed the literal destination without asking fsspec to parse its path.
        with path.open("w+b") as handle, uproot.recreate(handle) as output:
            output["old"] = "existing object"

    destination = str(path) if path_type == "str" else path
    if path_type == "url":
        destination = f"file://{path}"

    with getattr(uproot, mode)(destination) as output:
        output["new"] = "new object"

    if mode == "create":
        with pytest.raises(FileExistsError):
            uproot.create(destination)

    assert path.is_file()
    assert prefix.read_bytes() == b"unrelated prefix file"
    with path.open("rb") as handle, uproot.open(handle) as output:
        assert str(output["new"]) == "new object"
        assert ("old" in output) == (mode == "update")


def test_cached_remote_write_path(tmp_path):
    raw = f"memory://{tmp_path}/output.root"
    url = f"simplecache::{raw}"
    options = {"simplecache": {"cache_storage": str(tmp_path / "cache")}}
    with uproot.recreate(url, **options) as output:
        output["message"] = "remote object"

    with uproot.open(url, **options) as output:
        assert str(output["message"]) == "remote object"
