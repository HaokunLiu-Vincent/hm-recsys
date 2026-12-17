"""Tests of hmrec.stage5_close.storage (v2-s5-m4).

Three states: s1 (2 GiB, named by a lock), s1-x (1 GiB, named only by a finished milestone's
config; "s1" in "s1-x" must not count as s1), s5 (0.5 GiB, the state stage 6 starts from), and one
scratch state of 0 bytes. At 0.020 USD per GiB-month: 0.04, 0.02 and 0.01 USD a month.
"""

from pathlib import Path

import pytest

from hmrec.stage5_close.records import write_once
from hmrec.stage5_close.settings import StorageSettings
from hmrec.stage5_close.storage import (
    check_folder_totals,
    names_in_configs,
    parse_listing,
    state_rows,
)

GIB = 1024**3
LISTING = [
    "2026-12-17T01:59:06Z states/s1 | 10 objects, 2147483648 bytes | 5 s",
    "2026-12-17T01:59:11Z states/s1-x | 3 objects, 1073741824 bytes | 4 s",
    "2026-12-17T01:59:16Z states/s5 | 7 objects, 536870912 bytes | 4 s",
    "2026-12-17T01:59:20Z scratch/smoke | 2 objects, 0 bytes | 4 s",
    "bucket-size start 2026-12-17T02:01:15Z",
    "3758096384  gs://<bucket>/states",
]
SETTINGS = StorageSettings(0.020, "the test", ("configs/v2/a.lock.yaml",), "states/s5")
CONFIGS = {
    "configs/v2/a.lock.yaml": "model: states/s1/model/",
    "configs/v2/old.yaml": "read: [states/s1-x, states/s1]\nstate: states/s5",
}


def test_the_listing_is_parsed_and_other_lines_skipped() -> None:
    sizes = parse_listing(LISTING)
    assert [(size.state, size.objects, size.bytes) for size in sizes] == [
        ("states/s1", 10, 2 * GIB), ("states/s1-x", 3, GIB), ("states/s5", 7, GIB // 2),
        ("scratch/smoke", 2, 0)]  # fmt: skip
    with pytest.raises(ValueError, match="twice"):
        parse_listing([LISTING[0], LISTING[0]])


def test_the_states_must_add_up_to_the_folders_totals() -> None:
    sizes = parse_listing(LISTING)
    check_folder_totals(sizes, {"states": 3758096384, "scratch": 0})
    with pytest.raises(ValueError, match="the folder holds"):
        check_folder_totals(sizes, {"states": 3758096385, "scratch": 0})


def test_a_name_counts_only_whole() -> None:
    named = names_in_configs(CONFIGS)
    assert named["states/s1"] == {"configs/v2/a.lock.yaml", "configs/v2/old.yaml"}
    assert named["states/s1-x"] == {"configs/v2/old.yaml"}


def test_the_rows_mark_what_is_still_read() -> None:
    rows = {row["state"]: row for row in state_rows(parse_listing(LISTING), CONFIGS, SETTINGS)}
    assert rows["states/s1"]["status"] == "still read"
    assert rows["states/s1"]["still_read_by"] == "configs/v2/a.lock.yaml"
    assert rows["states/s1-x"]["status"] == "nothing reads it any more"
    assert rows["states/s5"]["status"] == "stage 6 starts from it"
    assert rows["scratch/smoke"]["status"] == "nothing reads it any more"
    assert (rows["states/s1"]["gib"], rows["states/s1"]["usd_per_month"]) == ("2.0", "0.04")
    total = rows["all listed states"]
    assert (total["bytes"], total["usd_per_month"]) == (str(3758096384), "0.07")


def test_a_table_is_written_once(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    write_once(path, ("a", "b"), [{"a": "1", "b": "2"}])
    write_once(path, ("a", "b"), [{"a": "1", "b": "2"}])
    with pytest.raises(ValueError, match="never replaced"):
        write_once(path, ("a", "b"), [{"a": "1", "b": "3"}])
