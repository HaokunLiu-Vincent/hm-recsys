"""Tests of the bill of stage 6's days (v2-s6-m4, hmrec.stage6_close.bill).

The jobs, by hand (a day of the billing report starts at 08:00 UTC: midnight Pacific winter time):

    one    C4, asked for at 09:00 on the 17th, ran 09:02-09:12: 600 s, 720 s from its creation;
    two    C4, asked for at 07:50 on the 18th, ran 07:55-08:05: 300 s on each side of midnight,
           600 s before it from its creation;
    three  N1, asked for at 10:00 on the 18th, ran 10:02-10:32: 1,800 s, 1,920 s from creation;
    a run of a pipeline that ended at 07:59:59 on the 18th, so on the 17th: its fee, 0.03 USD.
"""

from datetime import date

import pytest

from hmrec.stage5_close.billing import SkuRow, hours_by_machine
from hmrec.stage6_close.bill import (
    DAYS_COLUMNS,
    INCLUDED_COLUMNS,
    STORAGE_COLUMNS,
    day_rows,
    included_rows,
    jobs_inside,
    runs_inside,
    storage_rows,
)

FIRST, LAST = date(2026, 12, 17), date(2026, 12, 18)


def _job(label: str, machine: str, times: tuple[str, str, str], rate: str) -> dict[str, str]:
    """A row of jobs.csv with the columns the bill reads."""
    created, started, ended = (f"2026-12-{one}+00:00" for one in times)
    return {"label": label, "job_id": label, "kind": "pipeline-task", "milestone": "v2-s6-m4",
            "machine_type": machine, "accelerator": "none", "accelerator_count": "0",
            "created_at_utc": created, "started_at_utc": started, "finished_at_utc": ended,
            "wall_seconds": "600.0", "usd_per_hour": rate, "cost_usd": "1"}  # fmt: skip


JOBS = [
    _job("one", "c4-highcpu-16", ("17T09:00:00", "17T09:02:00", "17T09:12:00"), "0.8"),
    _job("two", "c4-highcpu-16", ("18T07:50:00", "18T07:55:00", "18T08:05:00"), "0.8"),
    _job("three", "n1-standard-8", ("18T10:00:00", "18T10:02:00", "18T10:32:00"), "0.9"),
    {**_job("run", "pipeline run", ("18T07:00:00", "18T07:00:01", "18T07:59:59"), ""),
     "kind": "pipeline-run", "cost_usd": "0.03"},
]  # fmt: skip


def test_the_hours_of_each_day_are_counted_in_pacific_time_and_in_both_spans() -> None:
    rows = day_rows(JOBS, FIRST, LAST)
    assert all(tuple(row) == DAYS_COLUMNS for row in rows)
    assert rows == [
        # (600 + 300) s and (720 + 600) s of C4; 0.25 h x 0.8 + the fee.
        {"day_pacific": "2026-12-17", "jobs": "2", "c4_hours_from_start": "0.25",
         "c4_hours_from_creation": "0.366667", "n1_hours_from_start": "0.0",
         "n1_hours_from_creation": "0.0", "runs": "1", "computed_usd": "0.23"},
        # 1,200 s and 1,620 s of C4, 1,800 s and 1,920 s of N1; 0.2667 + 0.45 + 0.03.
        {"day_pacific": "2026-12-18", "jobs": "3", "c4_hours_from_start": "0.333333",
         "c4_hours_from_creation": "0.45", "n1_hours_from_start": "0.5",
         "n1_hours_from_creation": "0.533333", "runs": "1", "computed_usd": "0.7467"},
    ]  # fmt: skip


def test_the_jobs_cut_to_the_period_are_what_stage_5s_functions_read() -> None:
    inside = jobs_inside(JOBS, FIRST, FIRST, "creation to end")
    assert [(row["label"], row["wall_seconds"]) for row in inside] == [
        ("one", "720.0"), ("two", "600.0"),
    ]  # fmt: skip
    hours = hours_by_machine(inside)["c4-highcpu-16"]
    assert (hours.jobs, hours.hours) == (2, pytest.approx(1320 / 3600))
    assert [row["label"] for row in runs_inside(JOBS, FIRST, FIRST)] == ["run"]
    assert runs_inside(JOBS, LAST, LAST) == []
    # A task that never got its machine has no start: its span begins when it was asked for.
    waited = {**JOBS[0], "started_at_utc": ""}
    assert jobs_inside([waited], FIRST, LAST, "start to end")[0]["wall_seconds"] == "720.0"
    with pytest.raises(ValueError, match="the job one has no end"):
        jobs_inside([{**JOBS[0], "finished_at_utc": ""}], FIRST, LAST, "start to end")


def test_the_jobs_of_one_milestone_inside_the_period_are_named() -> None:
    other = {**JOBS[2], "label": "other", "milestone": "v2-s6-m3"}
    rows = included_rows([*JOBS, other], FIRST, FIRST, "v2-s6-m4")
    assert all(tuple(row) == INCLUDED_COLUMNS for row in rows)
    assert [(row["label"], row["seconds_in_the_period"], row["of_seconds"]) for row in rows] == [
        ("one", "600.0", "600.0"), ("two", "300.0", "600.0"), ("run", "600.0", "600.0"),
    ]  # fmt: skip


def test_the_storage_a_day_comes_from_the_billed_price() -> None:
    skus = [SkuRow("Cloud Storage", "Standard Storage US Regional", 10.0, "gibibyte month", 0.3, 0),
            SkuRow("Artifact Registry", "Artifact Registry Storage", 4.0, "gibibyte month", 0.6,
                   0)]  # fmt: skip
    rows = storage_rows(skus, 100.0, FIRST, date(2026, 12, 21), 1.5, "AUD")
    assert all(tuple(row) == STORAGE_COLUMNS for row in rows)
    # Five days of a month of 31: 10 GiB-months are 10 x 31 / 5 = 62 GiB held; 0.03 a GiB-month.
    assert [(row["average_gib"], row["gib_now"], row["gib_now_is"]) for row in rows] == [
        ("62.0", "100.0", "listed"), ("62.0", "62.0", "the period's average"),
        ("24.8", "24.8", "the period's average"),
    ]  # fmt: skip
    # 100 x 0.03 / 31 = 0.0968 a day; / 1.5 = 0.0645 USD. The registry: 24.8 x 0.15 / 31 = 0.12.
    assert (rows[0]["cost_a_day"], rows[0]["usd_a_day"]) == ("0.0968", "0.0645")
    assert (rows[2]["cost_a_day"], rows[2]["usd_a_day"]) == ("0.12", "0.08")
