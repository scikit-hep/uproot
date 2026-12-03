# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import cramjam
import numpy
import pytest
import skhep_testdata

import uproot
from uproot.compression import ZSTD

DATA = b"uproot compression test " * 200


def test_zstd_backend_level_matches_root():
    """ROOT doubles the stored ZSTD level for the backend, capped at 22.

    ``505`` is ZSTD at ROOT level 5 and ROOT compresses it at backend level 10
    (``ZipZSTD.cxx``); passing 5 to zstd produced a larger frame than ROOT's.
    """
    assert ZSTD(5).code == 505
    assert ZSTD(5).backend_level == 10
    assert ZSTD(1).backend_level == 2
    assert ZSTD(9).backend_level == 18
    assert ZSTD(10).backend_level == 20
    assert ZSTD(11).backend_level == 22
    # ROOT accepts levels whose doubled value would exceed zstd's maximum and
    # clamps them, so uproot clamps the same way instead of rejecting the level.
    assert ZSTD(12).backend_level == 22
    assert ZSTD(22).backend_level == 22


def test_zstd_compresses_at_backend_level(monkeypatch):
    """The level handed to zstd must be the doubled one, not the stored one."""
    seen = {}
    original = cramjam.zstd.compress

    def record_level(data, level):
        seen["level"] = level
        return original(data, level=level)

    monkeypatch.setattr(cramjam.zstd, "compress", record_level)
    ZSTD(5).compress(DATA)

    assert seen == {"level": 10}

    # reading is unchanged: the decompressor never needs the level
    monkeypatch.undo()
    assert bytes(ZSTD(5).decompress(bytes(ZSTD(5).compress(DATA)), len(DATA))) == DATA


def test_zstd_root_written_505_reads_as_zstd_5():
    """ROOT's default ``505`` setting is ``ZSTD(5)``, which compresses at backend level 10."""
    path = skhep_testdata.data_path("uproot-HZZ-zstd.root")
    with uproot.open(path) as file:
        assert file.file.fCompress == 505
        assert file.file.compression == ZSTD(5)
        assert file.file.compression.backend_level == 10


@pytest.mark.parametrize("level", [1, 5, 9, 12, 22])
def test_zstd_write_round_trip(tmp_path, level):
    """The stored code is the ROOT level, whatever backend level it maps to."""
    data = numpy.arange(32_768, dtype=numpy.int32) % 32
    path = str(tmp_path / "zstd.root")

    with uproot.recreate(path, compression=ZSTD(level)) as file:
        file["events"] = {"x": data}

    with uproot.open(path) as file:
        assert file.file.fCompress == 500 + level
        assert file.file.compression == ZSTD(level)
        events = file["events"]
        assert [
            column.compression_settings
            for cluster in events.page_link_list
            for column in cluster
        ] == [500 + level]
        numpy.testing.assert_array_equal(events["x"].array(library="np"), data)
