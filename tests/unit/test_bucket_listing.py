"""Listings of a copied state (hmrec.bucket_listing; v2-s1-m1).

A hand-made listing of two sibling folders, as `gcloud storage objects list` prints
it (name, size, md5, crc32c; the hashes are made-up base64 text):

    states/a/state/current.json        10  m1  c1
    states/a/weeks/                     0  ""  AAAAAA==   folder marker, folder not empty
    states/a/weeks/x/step.json         20  m2  c2
    states/a/weeks/x/big.parquet      300  ""  c3        composed object: no md5
    states/ab/state/current.json       99  m9  c9        a folder whose name starts like "a"

The files of states/a are the three objects that are not the marker: 330 bytes.
"""

from pathlib import Path

import pytest

from hmrec.bucket_listing import (
    COPY_COLUMNS,
    ListedObject,
    compare_listings,
    copy_row,
    files_only,
    is_folder_marker,
    listing_file_name,
    objects_below,
    read_listing_record,
    require_v2_results_folder,
    write_listing_record,
)

LISTING = [
    ["states/a/state/current.json", "10", "m1", "c1"],
    ["states/a/weeks/", "0", "", "AAAAAA=="],
    ["states/a/weeks/x/step.json", "20", "m2", "c2"],
    ["states/a/weeks/x/big.parquet", "300", "", "c3"],
    ["states/ab/state/current.json", "99", "m9", "c9"],
]


def source() -> dict[str, ListedObject]:
    return objects_below(LISTING, "states/a")


def test_objects_below_keys_by_the_folder_and_skips_other_folders() -> None:
    objects = source()
    assert sorted(objects) == [
        "state/current.json",
        "weeks/",
        "weeks/x/big.parquet",
        "weeks/x/step.json",
    ]
    assert objects["weeks/x/big.parquet"] == ListedObject(300, "", "c3")
    assert objects_below(LISTING, "states/ab/") == {
        "state/current.json": ListedObject(99, "m9", "c9")
    }
    with pytest.raises(ValueError, match="listed twice"):
        objects_below([*LISTING, LISTING[0]], "states/a")
    with pytest.raises(ValueError, match="4 fields"):
        objects_below([["states/a/x", "1", "m"]], "states/a")


def test_a_folder_marker_is_an_empty_object_of_a_folder_or_of_the_root() -> None:
    marker = ListedObject(0, "", "AAAAAA==")
    assert is_folder_marker("weeks/", marker) and is_folder_marker("", marker)
    assert not is_folder_marker("weeks/x/empty.json", marker)  # an empty FILE
    assert not is_folder_marker("weeks/", ListedObject(5, "m", "c"))
    assert sorted(files_only(source())) == [
        "state/current.json",
        "weeks/x/big.parquet",
        "weeks/x/step.json",
    ]


def test_an_exact_copy_has_no_difference() -> None:
    copy = objects_below([[f"states/b/{key}", *row[1:]] for key, row in _keyed()], "states/b")
    assert compare_listings(source(), copy) == []


def test_every_kind_of_difference_is_reported() -> None:
    copy = dict(source())
    del copy["state/current.json"]
    copy["weeks/x/step.json"] = ListedObject(21, "m2", "c2")  # another size
    copy["weeks/x/big.parquet"] = ListedObject(300, "", "zz")  # another crc32c
    copy["weeks/x/extra.json"] = ListedObject(5, "m5", "c5")
    assert compare_listings(source(), copy) == [
        "state/current.json: missing",
        "weeks/x/big.parquet: ListedObject(size_bytes=300, md5='', crc32c='zz'), "
        "expected ListedObject(size_bytes=300, md5='', crc32c='c3')",
        "weeks/x/step.json: ListedObject(size_bytes=21, md5='m2', crc32c='c2'), "
        "expected ListedObject(size_bytes=20, md5='m2', crc32c='c2')",
        "weeks/x/extra.json: not in the source",
    ]
    # An md5 that appears where the source has none is a difference too.
    with_md5 = dict(source(), **{"weeks/x/big.parquet": ListedObject(300, "m3", "c3")})
    assert len(compare_listings(source(), with_md5)) == 1


def test_folder_markers_are_not_compared() -> None:
    # As in the first copy of v2-s1-m1: rsync copied no marker, so the copy lacks the
    # marker of the state's folder (""), of a folder with files ("weeks/") and of an
    # EMPTY folder ("weeks/x/.staging/"). None of them holds a byte.
    marker = ListedObject(0, "", "AAAAAA==")
    with_markers = dict(source(), **{"": marker, "weeks/x/.staging/": marker})
    copy = files_only(with_markers)
    assert compare_listings(with_markers, copy) == []
    assert compare_listings(copy, with_markers) == []
    # An empty FILE is compared like any other file.
    empty_file = dict(source(), **{"weeks/x/.keep": ListedObject(0, "", "AAAAAA==")})
    assert compare_listings(empty_file, source()) == ["weeks/x/.keep: missing"]


def test_a_listing_record_is_written_once_and_read_back(tmp_path: Path) -> None:
    record = tmp_path / listing_file_name("states/s1m1-v1-after-v4")
    assert record.name == "state_copy_s1m1-v1-after-v4.csv"
    write_listing_record(record, source())
    assert record.read_text(encoding="utf-8").splitlines() == [
        "key,size_bytes,md5_base64,crc32c_base64",
        "state/current.json,10,m1,c1",
        "weeks/x/big.parquet,300,,c3",
        "weeks/x/step.json,20,m2,c2",
    ]
    # The record holds the files; the marker "weeks/" is left out.
    assert read_listing_record(record) == files_only(source())
    assert compare_listings(read_listing_record(record), source()) == []
    with pytest.raises(FileExistsError):
        write_listing_record(record, source())


def test_the_records_go_to_a_v2_milestone_folder_and_sum_the_copy(tmp_path: Path) -> None:
    results = tmp_path / "results"
    require_v2_results_folder(results / "v2_s1_m1", results)
    for wrong in (results / "m13_cloud", results / "v2_s1_m1" / "deeper", tmp_path / "v2_s1_m1"):
        with pytest.raises(ValueError, match="v2_s<n>_m<n>"):
            require_v2_results_folder(wrong, results)
    row = copy_row(
        "2026-12-03T10:00:00+00:00",
        "states/a",
        "states/b",
        source(),
        "results/v2_s1_m1/state_copy_b.csv",
        ("f" * 40, False),
    )
    assert tuple(row) == COPY_COLUMNS
    # Files only: 3 of the 4 objects (the marker "weeks/" is not counted), 330 bytes.
    assert (row["objects"], row["size_bytes"], row["git_dirty"]) == ("3", "330", "False")


def _keyed() -> list[tuple[str, list[str]]]:
    """The rows of states/a with their keys."""
    prefix = "states/a/"
    return [(row[0].removeprefix(prefix), row) for row in LISTING if row[0].startswith(prefix)]
