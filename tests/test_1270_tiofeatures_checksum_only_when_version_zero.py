# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import struct

import numpy

import uproot
import uproot.models.TTree

_kByteCountMask = 0x40000000

_checksum = b"\x1a\xa1\x2f\x10"


class _Source:
    file_path = "the-file.root"

    def chunk(self, start, stop):
        raise AssertionError("the whole record is already in the chunk")


class _File:
    custom_classes = None
    file_path = "the-file.root"

    def class_named(self, classname, version=None):
        return uproot.classes[classname]


def read_tiofeatures(record):
    """Deserialize one ``ROOT::TIOFeatures`` record, returning it and the bytes used.

    The record is followed by padding so that an over-read stays inside the chunk
    and is reported as a byte count mismatch rather than as a short buffer.
    """
    chunk = uproot.source.chunk.Chunk.wrap(
        _Source(), numpy.frombuffer(record + b"\x00" * 16, dtype=numpy.uint8)
    )
    cursor = uproot.source.cursor.Cursor(0)
    file = _File()
    obj = uproot.models.TTree.Model_ROOT_3a3a_TIOFeatures.read(
        chunk, cursor, {}, file, file, None
    )
    return obj, cursor.index


def test_version_zero_is_followed_by_the_class_checksum():
    record = struct.pack(">IH", _kByteCountMask | 7, 0) + _checksum + b"\xc2"
    obj, used = read_tiofeatures(record)
    assert obj.member("fIOBits") == 0xC2
    assert obj.num_bytes == 11
    assert used == 11


def test_a_real_version_has_no_class_checksum():
    record = struct.pack(">IH", _kByteCountMask | 3, 1) + b"\xc2"
    obj, used = read_tiofeatures(record)
    assert obj.member("fIOBits") == 0xC2
    assert obj.num_bytes == 7
    assert used == 7
