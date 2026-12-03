# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import pytest
import skhep_testdata

import uproot

FILES = [
    "test_stl_containers_rntuple_v1-0-0-0.root",
    "test_nested_structs_rntuple_v1-0-0-0.root",
    "test_extension_columns_rntuple_v1-0-0-0.root",
    "test_class_inheritance_rntuple_v1-0-0-1.root",
    "test_atomic_bitset_rntuple_v1-0-0-0.root",
    "ntpl001_staff_rntuple_v1-0-0-0.root",
]


def _subfield_ids_by_scanning(rntuple, fid):
    """The sub-fields of a field, found by scanning all field records."""
    ids = []
    for i, record in enumerate(rntuple.field_records):
        if record.parent_field_id != fid or record.parent_field_id == i:
            continue
        if rntuple.all_fields[i].is_anonymous:
            # anonymous fields are replaced by their children
            ids.extend(_subfield_ids_by_scanning(rntuple, i))
        else:
            ids.append(i)
    return ids


@pytest.mark.parametrize("filename", FILES)
def test_subfields_match_a_scan_of_all_field_records(filename):
    with uproot.open(skhep_testdata.data_path(filename)) as file:
        rntuple = file[file.keys(filter_classname="ROOT::RNTuple", cycle=False)[0]]
        assert len(rntuple.all_fields) == len(rntuple.field_records)
        for fid, field in enumerate(rntuple.all_fields):
            assert [f._fid for f in field.fields] == _subfield_ids_by_scanning(
                rntuple, fid
            )


def test_keys_do_not_scan_all_field_records_per_field():
    with uproot.open(
        skhep_testdata.data_path("test_stl_containers_rntuple_v1-0-0-0.root")
    ) as file:
        rntuple = file["ntuple"]
        records = rntuple.field_records
        n = len(records)
        assert n > 10

        class CountingList(list):
            iterations = 0

            def __iter__(self):
                CountingList.iterations += 1
                return super().__iter__()

        rntuple._field_records = CountingList(records)
        # Drop everything derived from the field records, so that listing the
        # keys has to read them again.
        rntuple._related_ids_ = None
        rntuple._tuple_field_ids_ = None
        rntuple._field_names = None
        rntuple._fields = None
        rntuple._all_fields = None
        rntuple._lookup = None

        keys = rntuple.keys(recursive=True)
        assert len(keys) > 0
        # The records must have been read, but not once per field: a scan per
        # field would iterate over the records ~n times.
        assert 1 <= CountingList.iterations < n
