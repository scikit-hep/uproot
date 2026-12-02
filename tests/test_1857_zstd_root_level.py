# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import cramjam
import numpy
import pytest
import skhep_testdata

import uproot
import uproot.compression
from uproot.compression import ZSTD

DATA = b"uproot compression test " * 200


def decompress(block, uncompressed_bytes):
    source = uproot.source.chunk.Source()
    source._file_path = "test.root"
    chunk = uproot.source.chunk.Chunk.wrap(
        source, numpy.frombuffer(block, dtype=numpy.uint8)
    )
    cursor = uproot.source.cursor.Cursor(0)
    out = uproot.compression.decompress(
        chunk, cursor, {}, len(block), uncompressed_bytes
    )
    return bytes(out.raw_data)


def test_zstd_backend_level_matches_root():
    """ROOT doubles the stored ZSTD level for the backend, capped at 22.

    ``505`` is ZSTD at ROOT level 5 and ROOT compresses it at backend level 10
    (``ZipZSTD.cxx``); passing 5 to zstd produced a larger frame than ROOT's.
    """
    assert ZSTD(5).code == 505
    assert ZSTD(5).backend_level == 10
    assert ZSTD(1).backend_level == 2
    assert ZSTD(9).backend_level == 18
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


def test_zstd_hzz_basket_matches_backend_level_10():
    """A basket from a ROOT-written ``505`` file, recompressed by Uproot.

    ROOT stores ``505`` and compresses at backend level 10, so ``ZSTD(5)`` must
    produce exactly what the installed encoder produces at level 10, and not
    what it produces at the stored level 5.
    """
    plain_path = skhep_testdata.data_path("uproot-HZZ-uncompressed.root")
    zstd_path = skhep_testdata.data_path("uproot-HZZ-zstd.root")

    with uproot.open(plain_path) as plain, uproot.open(zstd_path) as reference:
        assert reference.file.fCompress == 505
        assert reference.file.compression == ZSTD(5)

        plain_branch = plain["events/NMuon"]
        reference_branch = reference["events/NMuon"]
        assert plain_branch.basket_entry_start_stop(
            0
        ) == reference_branch.basket_entry_start_stop(0)

        payload = (
            plain_branch.basket_key(0)
            .get_uncompressed_chunk_cursor()[0]
            .raw_data.tobytes()
        )
        decoded = (
            reference_branch.basket_key(0)
            .get_uncompressed_chunk_cursor()[0]
            .raw_data.tobytes()
        )
        assert payload == decoded

    block = bytes(uproot.compression.compress(payload, ZSTD(5)))
    assert block.startswith(b"ZS\x01")
    frame = block[9:]

    assert frame == bytes(cramjam.zstd.compress(payload, level=10))
    # the check above is only meaningful if the two levels differ on this payload
    # (a small repetitive payload can compress identically at both)
    at_stored_level = bytes(cramjam.zstd.compress(payload, level=5))
    assert frame != at_stored_level
    assert len(frame) < len(at_stored_level)
    assert decompress(block, len(payload)) == payload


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
        numpy.testing.assert_array_equal(file["events/x"].array(library="np"), data)
