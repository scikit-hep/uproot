# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import io
import pickle
import struct
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import skhep_testdata
import xxhash

import uproot


def _link_attribute_sets(path: Path, specs: list[tuple[str, str]]) -> Path:
    """
    Links one or more already-written RNTuples in ``path`` as attribute sets
    inside ``main``'s footer envelope (v1.0.1.0 LinkedAttributeSetRecord layout).
    """
    with uproot.open(path) as f:
        main_key = f.key("main")
        main_anchor_seek = main_key.data_cursor.index + 6
        f_seek = f["main"].member("fSeekFooter")
        f_len = f["main"].member("fLenFooter")
        attr_seeks = []
        for ntuple_key, attr_name in specs:
            attr_key = f.key(ntuple_key)
            attr_seeks.append(
                (
                    attr_name,
                    attr_key.data_cursor.index,
                    attr_key.data_compressed_bytes,
                    attr_key.data_uncompressed_bytes,
                )
            )

    record_frames = b""
    for attr_name, attr_anchor_seek, attr_comp, attr_uncomp in attr_seeks:
        name_bytes = attr_name.encode("utf-8")
        attr_record = (
            struct.pack("<HHI", 1, 0, attr_uncomp)
            + struct.pack("<iQ", attr_comp, attr_anchor_seek)
            + struct.pack("<I", len(name_bytes))
            + name_bytes
        )
        record_frames += struct.pack("<q", len(attr_record) + 8) + attr_record

    list_frame = (
        struct.pack("<qI", -(len(record_frames) + 12), len(specs)) + record_frames
    )

    raw = bytearray(path.read_bytes())
    anchor_bytes = bytearray(raw[main_anchor_seek : main_anchor_seek + 72])
    struct.pack_into(">H", anchor_bytes, 4, 1)

    old_footer_bytes = bytes(raw[f_seek : f_seek + f_len])
    new_body = old_footer_bytes[16:-8] + list_frame

    new_footer_len = 16 + len(new_body) + 8
    env_header = struct.pack("<H6sQ", 2, b"\x00" * 6, new_footer_len)
    footer_without_cksum = env_header + new_body
    footer_cksum = xxhash.xxh3_64_intdigest(footer_without_cksum)
    new_footer = footer_without_cksum + struct.pack("<Q", footer_cksum)

    new_footer_seek = len(raw)
    raw.extend(new_footer)

    struct.pack_into(
        ">QQQ", anchor_bytes, 32, new_footer_seek, new_footer_len, new_footer_len
    )
    new_anchor_cksum = xxhash.xxh3_64_intdigest(bytes(anchor_bytes[:64]))
    anchor_bytes[64:72] = struct.pack(">Q", new_anchor_cksum)
    raw[main_anchor_seek : main_anchor_seek + 72] = anchor_bytes

    path.write_bytes(raw)
    return path


def _create_standard_attribute_file(path: Path) -> Path:
    with uproot.recreate(path) as f:
        f.mkrntuple("main", {"x": np.arange(25, dtype=np.int32)})
        f.mkrntuple(
            "attr",
            {
                "_rangeStart": np.array([0, 10, 5, 20], dtype=np.uint64),
                "_rangeLen": np.array([10, 15, 10, 0], dtype=np.uint64),
                "_userData": ak.Array(
                    [
                        {
                            "note": "run_a",
                            "energy": 13.6,
                            "meta": {"run": 101, "tags": [1, 2]},
                        },
                        {
                            "note": "run_b",
                            "energy": 14.0,
                            "meta": {"run": 102, "tags": [3]},
                        },
                        {
                            "note": "overlap",
                            "energy": 13.8,
                            "meta": {"run": 103, "tags": []},
                        },
                        {
                            "note": "empty_range",
                            "energy": 0.0,
                            "meta": {"run": 104, "tags": [4]},
                        },
                    ]
                ),
            },
        )
    return _link_attribute_sets(path, [("attr", "run_conditions")])


def test_rntuple_attributes_full_lifecycle(tmp_path):
    path = _create_standard_attribute_file(tmp_path / "attrs.root")
    with uproot.open(path) as f:
        main = f["main"]

        assert "run_conditions" in main.attribute_sets
        assert len(main.attribute_sets) == 1
        assert list(main.attribute_sets.keys()) == ["run_conditions"]

        attr = main.attribute_set("run_conditions")
        assert attr.name == "run_conditions"
        assert attr.schema_version == (1, 0)
        assert attr.parent is main
        assert attr.ntuple.parent is main
        assert attr.num_entries == 4
        assert attr.description == ""
        assert attr.title == ""
        assert attr.path == "/main;1:run_conditions"
        assert attr.ntuple.object_path == "/main;1:attr"
        assert attr.ntuple.cache_key.endswith(":attr")

        # Top-level field iteration, length, membership, and recursive keys
        assert len(attr) == 3
        assert [field.name for field in attr] == ["note", "energy", "meta"]
        assert attr.keys() == ["note", "energy", "meta", "meta.run", "meta.tags"]
        assert "note" in attr
        assert "meta.run" in attr
        assert "_userData" not in attr
        assert "_rangeStart" not in attr

        assert attr["note"].array().to_list() == [
            "run_a",
            "run_b",
            "overlap",
            "empty_range",
        ]
        assert attr["meta.run"].array().to_list() == [101, 102, 103, 104]

        # Range accessors and zero-length / overlapping intervals
        assert attr.ranges == [(0, 10), (10, 25), (5, 15), (20, 20)]
        assert attr.range_start.tolist() == [0, 10, 5, 20]
        assert attr.range_len.tolist() == [10, 15, 10, 0]
        assert attr.range_end.tolist() == [10, 25, 15, 20]

        assert attr.locate_range(-1) is None
        assert attr.locate_ranges(-1) == []
        assert attr.locate_range(0) == 0
        assert attr.locate_ranges(0) == [0]
        assert attr.locate_ranges(7) == [0, 2]
        assert attr.locate_ranges(12) == [1, 2]
        assert attr.locate_ranges(20) == [1]  # zero-length row 3 is excluded
        assert attr.locate_range(25) is None

        # Single-row and multi-row lookups
        row0 = attr.for_entry(2)
        assert row0 is not None
        assert row0.attribute_set is attr
        assert row0.index == 0
        assert row0.range == (0, 10)
        assert row0.range_start == 0
        assert row0.range_end == 10
        assert list(row0.keys()) == ["note", "energy", "meta"]
        assert list(row0) == ["note", "energy", "meta"]
        assert len(row0) == 3
        assert "note" in row0
        assert "nonexistent" not in row0
        assert row0["note"] == "run_a"
        assert float(row0["energy"]) == 13.6
        assert row0["meta"] == {"run": 101, "tags": [1, 2]}
        assert row0["meta.run"] == 101
        assert row0.to_dict() == {
            "note": "run_a",
            "energy": pytest.approx(13.6),
            "meta": {"run": 101, "tags": [1, 2]},
        }

        overlap_rows = attr.rows_for_entry(7)
        assert [r.index for r in overlap_rows] == [0, 2]
        assert [r["note"] for r in overlap_rows] == ["run_a", "overlap"]
        assert attr.rows_for_entry(25) == []

        assert attr.for_entry(25) is None
        assert attr.for_entry(25, default="missing") == "missing"

        # Arrays API across Awkward, NumPy, filters, and iterate
        ak_all = attr.arrays()
        assert ak_all.fields == ["note", "energy", "meta"]
        assert ak_all.note.to_list() == ["run_a", "run_b", "overlap", "empty_range"]

        ak_filtered = attr.arrays(["note"])
        assert ak_filtered.fields == ["note"]
        assert ak_filtered.note.to_list() == [
            "run_a",
            "run_b",
            "overlap",
            "empty_range",
        ]

        np_out = attr.arrays(["note", "energy"], library="np")
        assert set(np_out.keys()) == {"note", "energy"}
        assert np_out["note"].tolist() == ["run_a", "run_b", "overlap", "empty_range"]
        assert np_out["energy"].tolist() == [13.6, 14.0, 13.8, 0.0]

        zipped = attr.arrays(["note", "energy"], how=dict)
        assert set(zipped.keys()) == {"note", "energy"}

        chunks = [c.note.to_list() for c in attr.iterate(["note"], step_size=2)]
        assert chunks == [["run_a", "run_b"], ["overlap", "empty_range"]]

        # Deep filter_name should match relative to attribute fields, not _userData
        assert attr.keys(filter_name="meta.run") == ["meta.run"]

        # repr formatting
        assert "<RNTupleAttributeSet 'run_conditions'" in repr(attr)
        assert "3 attributes" in repr(attr)
        assert "4 entries" in repr(attr)
        assert "<RNTupleAttributeRow 'run_conditions' [0, 10) entry=0" in repr(row0)

        # Error handling
        with pytest.raises(KeyError, match="has no attribute set 'nonexistent'"):
            main.attribute_set("nonexistent")
        with pytest.raises(uproot.KeyInFileError):
            _ = attr["nonexistent"]


def test_rntuple_attributes_fallback_and_empty_user_data(tmp_path):
    # Attribute set without _userData and without _rangeStart/_rangeLen
    path_no_wrapper = tmp_path / "no_wrapper.root"
    with uproot.recreate(path_no_wrapper) as f:
        f.mkrntuple("main", {"x": np.array([1, 2, 3], dtype=np.int32)})
        f.mkrntuple("attr_raw", {"tag": ["a", "b"]})
    _link_attribute_sets(path_no_wrapper, [("attr_raw", "raw_attrs")])

    with uproot.open(path_no_wrapper) as f:
        attr = f["main"].attribute_set("raw_attrs")
        assert attr.keys() == ["tag"]
        assert attr.range_start.tolist() == []
        assert attr.range_len.tolist() == []
        assert attr.ranges == []
        assert attr.for_entry(0) is None
        assert attr.arrays().tag.to_list() == ["a", "b"]

    # Attribute set with empty _userData struct (marker range only)
    path_empty_ud = tmp_path / "empty_ud.root"
    with uproot.recreate(path_empty_ud) as f:
        f.mkrntuple("main", {"x": np.array([1, 2], dtype=np.int32)})
        f.mkrntuple(
            "attr_marker",
            {
                "_rangeStart": np.array([0], dtype=np.uint64),
                "_rangeLen": np.array([2], dtype=np.uint64),
                "_userData": ak.Array([{}]),
            },
        )
    _link_attribute_sets(path_empty_ud, [("attr_marker", "markers")])

    with uproot.open(path_empty_ud) as f:
        attr = f["main"].attribute_set("markers")
        assert attr.keys() == []
        row = attr.for_entry(1)
        assert row is not None
        assert row.to_dict() == {}


def test_rntuple_attributes_empty_in_v1010():
    filename = skhep_testdata.data_path("ntpl001_staff_rntuple_v1-0-1-0.root")
    with uproot.open(filename) as f:
        obj = f["Staff"]
        assert obj.attribute_sets == {}
        with pytest.raises(KeyError, match="has no attribute set 'something'"):
            obj.attribute_set("something")


def test_rntuple_attributes_empty_in_v1000():
    filename = skhep_testdata.data_path("ntpl001_staff_rntuple_v1-0-0-0.root")
    with uproot.open(filename) as f:
        obj = f["Staff"]
        assert obj.attribute_sets == {}
        with pytest.raises(KeyError, match="has no attribute set 'something'"):
            obj.attribute_set("something")


def test_rntuple_attributes_pickle(tmp_path):
    path = _create_standard_attribute_file(tmp_path / "attrs_pickle.root")
    with uproot.open(path) as f:
        main = f["main"]
        attr = main.attribute_set("run_conditions")
        assert attr.ranges == [(0, 10), (10, 25), (5, 15), (20, 20)]

        unpickled_main = pickle.loads(pickle.dumps(main))
        unpickled_attr = unpickled_main.attribute_set("run_conditions")
        assert unpickled_attr.ranges == [(0, 10), (10, 25), (5, 15), (20, 20)]
        assert unpickled_attr["note"].array().to_list() == [
            "run_a",
            "run_b",
            "overlap",
            "empty_range",
        ]

        unpickled_direct = pickle.loads(pickle.dumps(attr))
        assert unpickled_direct.for_entry(7)["note"] == "run_a"


def test_rntuple_attributes_show(tmp_path):
    path = _create_standard_attribute_file(tmp_path / "attrs_show.root")
    with uproot.open(path) as f:
        attr = f["main"].attribute_set("run_conditions")
        s = io.StringIO()
        attr.show(stream=s)
        out = s.getvalue()
        assert "run_conditions (ROOT::RNTupleAttributeSet)" in out
        assert "note (std::string)" in out
        assert "energy (double)" in out


def test_rntuple_attributes_pandas(tmp_path):
    pandas = pytest.importorskip("pandas")
    path = _create_standard_attribute_file(tmp_path / "attrs_pd.root")
    with uproot.open(path) as f:
        attr = f["main"].attribute_set("run_conditions")
        pd_out = attr.arrays(["note", "energy"], library="pd")
        assert isinstance(pd_out, pandas.DataFrame)
        assert list(pd_out.columns) == ["note", "energy"]
        assert pd_out["note"].tolist() == ["run_a", "run_b", "overlap", "empty_range"]
        assert pd_out["energy"].tolist() == [13.6, 14.0, 13.8, 0.0]


def test_rntuple_attributes_compressed_anchor(tmp_path):
    path = _create_standard_attribute_file(tmp_path / "attrs_compressed.root")
    raw = bytearray(path.read_bytes())
    with uproot.open(path) as f:
        main = f["main"]
        record = main.footer.linked_attribute_sets[0]
        anchor_offset = record.locator.offset
        anchor_uncomp = record.anchor_uncompressed_size
        main_anchor_seek = f.key("main").data_cursor.index + 6
        f_seek = main.member("fSeekFooter")
        f_len = main.member("fLenFooter")

    anchor_bytes = bytes(raw[anchor_offset : anchor_offset + anchor_uncomp])
    compressed_anchor = uproot.compression.compress(anchor_bytes, uproot.ZLIB(9))
    assert len(compressed_anchor) < anchor_uncomp

    comp_anchor_seek = len(raw)
    raw.extend(compressed_anchor)

    name_bytes = b"run_conditions"
    attr_record = (
        struct.pack("<HHI", 1, 0, anchor_uncomp)
        + struct.pack("<iQ", len(compressed_anchor), comp_anchor_seek)
        + struct.pack("<I", len(name_bytes))
        + name_bytes
    )
    record_frame = struct.pack("<q", len(attr_record) + 8) + attr_record
    list_frame = struct.pack("<qI", -(len(record_frame) + 12), 1) + record_frame

    old_footer_bytes = bytes(raw[f_seek : f_seek + f_len])
    # Replace the trailing linked_attribute_sets list frame with the compressed-anchor one
    prev_body = old_footer_bytes[16 : -(8 + len(list_frame))]
    new_body = prev_body + list_frame
    new_footer_len = 16 + len(new_body) + 8
    env_header = struct.pack("<H6sQ", 2, b"\x00" * 6, new_footer_len)
    footer_without_cksum = env_header + new_body
    footer_cksum = xxhash.xxh3_64_intdigest(footer_without_cksum)
    new_footer = footer_without_cksum + struct.pack("<Q", footer_cksum)

    new_footer_seek = len(raw)
    raw.extend(new_footer)

    main_anchor = bytearray(raw[main_anchor_seek : main_anchor_seek + 72])
    struct.pack_into(
        ">QQQ", main_anchor, 32, new_footer_seek, new_footer_len, new_footer_len
    )
    main_anchor[64:72] = struct.pack(
        ">Q", xxhash.xxh3_64_intdigest(bytes(main_anchor[:64]))
    )
    raw[main_anchor_seek : main_anchor_seek + 72] = main_anchor
    path.write_bytes(bytes(raw))

    with uproot.open(path) as f:
        attr = f["main"].attribute_set("run_conditions")
        assert attr.ranges == [(0, 10), (10, 25), (5, 15), (20, 20)]
        assert attr["note"].array().to_list() == [
            "run_a",
            "run_b",
            "overlap",
            "empty_range",
        ]
