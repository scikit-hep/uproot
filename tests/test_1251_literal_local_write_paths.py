# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

import uproot


@pytest.mark.skipif(
    sys.platform == "win32", reason="Colons are not valid in Windows filenames"
)
@pytest.mark.parametrize("mode", ["create", "recreate", "update"])
@pytest.mark.parametrize("path_type", ["str", "path", "url", "local", "file-short"])
@pytest.mark.parametrize("in_directory", [False, True])
@pytest.mark.parametrize("relative", [False, True])
def test_literal_local_write_paths(
    tmp_path, monkeypatch, mode, path_type, in_directory, relative
):
    monkeypatch.chdir(tmp_path)
    parent = Path() if relative else tmp_path
    path = (
        parent / "part::directory" / "output.root"
        if in_directory
        else parent / "part::output.root"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = tmp_path / "part"
    prefix.write_bytes(b"unrelated prefix file")

    if mode != "create":
        # Seed the literal destination without asking fsspec to parse its path.
        with path.open("w+b") as handle, uproot.recreate(handle) as output:
            output["old"] = "existing object"

    destination = str(path) if path_type == "str" else path
    if relative and path_type == "str":
        # A leading ./ disambiguates a string from fsspec's protocol chains.
        destination = f"./{path}"
    if path_type == "url":
        destination = f"file://{path}"
    elif path_type == "local":
        destination = f"local://{path}"
    elif path_type == "file-short":
        destination = f"file:{path}"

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


@pytest.mark.skipif(
    sys.platform == "win32", reason="Colons are not valid in Windows filenames"
)
@pytest.mark.parametrize("mode", ["create", "recreate", "update"])
@pytest.mark.parametrize(
    ("destination", "filename"),
    [
        (Path("memory::output.root"), "memory::output.root"),
        (Path("data::output.root"), "data::output.root"),
        (Path("data:output.root"), "data:output.root"),
        ("data:output.root", "data:output.root"),
    ],
)
def test_relative_path_with_protocol_name(
    tmp_path, monkeypatch, mode, destination, filename
):
    monkeypatch.chdir(tmp_path)
    path = Path(filename)
    with path.open("w+b") as handle, uproot.recreate(handle) as output:
        output["old"] = "existing object"
    if mode == "create":
        path.unlink()
    with getattr(uproot, mode)(destination) as output:
        output["new"] = "local object"
    assert list(tmp_path.iterdir()) == [tmp_path / filename]
    with path.open("rb") as handle, uproot.open(handle) as output:
        assert str(output["new"]) == "local object"
        assert ("old" in output) == (mode == "update")


@pytest.mark.parametrize("mode", ["create", "recreate", "update"])
def test_bytes_write_path_has_clear_error(tmp_path, mode):
    with pytest.raises(TypeError, match=r"file path.*not bytes"):
        getattr(uproot, mode)(os.fsencode(tmp_path / "output.root"))
    assert not list(tmp_path.iterdir())


def test_remote_path_object_keeps_url_handling(tmp_path, monkeypatch):
    import fsspec

    filesystem = fsspec.filesystem("memory")
    destination = f"{tmp_path}/remote-path.root"
    calls = []

    def url_to_fs(url, **options):
        calls.append(url)
        return filesystem, destination

    monkeypatch.setattr(fsspec.core, "url_to_fs", url_to_fs)
    with uproot.recreate(Path("https://example.test/output.root")) as output:
        output["message"] = "remote object"
    assert calls == ["https://example.test/output.root"]
    with filesystem.open(destination, "rb") as handle, uproot.open(handle) as output:
        assert str(output["message"]) == "remote object"
    filesystem.rm(destination)


def test_cached_remote_write_path(tmp_path):
    raw = f"memory://{tmp_path}/output.root"
    url = f"simplecache::{raw}"
    options = {"simplecache": {"cache_storage": str(tmp_path / "cache")}}
    with uproot.recreate(url, **options) as output:
        output["message"] = "remote object"

    with uproot.open(url, **options) as output:
        assert str(output["message"]) == "remote object"
