"""What the bucket must hold after each step of phase 2 (v2-s7-m0)."""

import pytest

from hmrec.stage7_cleanup import steps
from hmrec.stage7_cleanup.lists import Listed

WORK = "states/p-20200916-a1"
KEPT = Listed("states/p/pointer/current.json", 5, "", "k")
SHARD = Listed(f"{WORK}/prerank/S01/table/part-0.parquet", 100, "", "s")
RECORD = Listed(f"{WORK}/prerank/S01/table.json", 10, "", "r")
MODEL = Listed(f"{WORK}/ranking/T4/model.txt", 20, "", "m")
PROBE = Listed("scratch/probe/jobs/a.json", 1, "", "a")
OTHER = Listed("scratch/probe/jobs/b.json", 2, "", "b")
STAYS, GOES = [KEPT], [SHARD, RECORD, MODEL, PROBE, OTHER]
NEW = Listed("states/p/jobs/retention.ended.json", 7, "", "n")


def judged(now: list[Listed], gone: steps.Gone, written: list[Listed]) -> dict[str, str]:
    return steps.step_row("a step", now, (STAYS, GOES), (gone, written), "2026-12-27T10:00:00Z")


def test_before_the_first_step_the_bucket_is_the_two_lists() -> None:
    row = judged([*STAYS, *GOES], steps.Gone(), [])
    assert (row["passed"], row["objects"], row["bytes"]) == ("True", "6", "138")
    assert (row["gone_by_now"], row["bytes_gone_by_now"]) == ("0", "0")
    assert "6 of 6 listed ones unchanged" in row["seen"]
    # One object fewer, one more, or one with another hash, and nobody named it.
    changed = Listed(MODEL.key, MODEL.size, "", "other")
    for now in (GOES, [*STAYS, *GOES, NEW], [KEPT, SHARD, RECORD, changed, PROBE, OTHER]):
        assert judged(now, steps.Gone(), [])["passed"] == "False"


def test_a_step_takes_away_exactly_what_it_names() -> None:
    week = steps.Gone(weeks=(WORK,))
    # The retention command deletes a shard's folder and its record; the week's model stays.
    row = judged([KEPT, MODEL, PROBE, OTHER, NEW], week, [NEW])
    assert (row["passed"], row["gone_by_now"], row["bytes_gone_by_now"]) == ("True", "2", "110")
    both = steps.Gone(keys=(PROBE.key,), folders=("scratch/probe",), weeks=(WORK,))
    assert judged([KEPT, MODEL], both, [])["gone_by_now"] == "4"  # one object is named twice
    assert judged([KEPT, MODEL], both, [])["passed"] == "True"
    # A named object is still there; one that nobody named is gone; a new one has no name.
    assert judged([KEPT, MODEL, OTHER], both, [])["passed"] == "False"
    assert judged([KEPT], both, [])["passed"] == "False"
    assert judged([KEPT, MODEL, NEW], both, [])["passed"] == "False"


def test_a_name_that_fits_nothing_of_the_delete_list_is_refused() -> None:
    for gone in (
        steps.Gone(keys=(KEPT.key,)),  # a kept object
        steps.Gone(folders=("scratch/pro",)),  # the beginning of a folder's name
        steps.Gone(weeks=("states/p-20200923-a1",)),
    ):
        with pytest.raises(ValueError, match="names nothing of the delete list"):
            steps.named_objects(GOES, gone)
