"""One unit of a tick: skipped when finished, recorded last, a failure kept (v2-s6-m1; §6.3)."""

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from hmrec.job_once import JOB_KEY_PATTERN
from hmrec.tick_v2.guard import RunIdentity, TickPlan
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.records import TASK_ROWS_DIR, FileEntry, read_json, task_rows, write_task_row
from hmrec.tick_v2.task import (
    InjectedFailure,
    UnitContext,
    check_injection,
    inject_after,
    run_unit,
    try_key,
)

T4 = date(2020, 9, 16)
PLAN = TickPlan(T4, "T4", 1, "open", "states/s6m1-rehearsal-20200916-a1", True, ("T4",))
IDENTITY = RunIdentity("101", "a" * 40, "sha256:" + "1" * 64, "sha256:" + "2" * 64)


def context(tmp_path: Path, fail_task: str = "") -> UnitContext:
    """A unit (c1-ingest) of a made-up pipeline state."""
    state = PipelineState(tmp_path / "states" / "s6m1-rehearsal")
    return UnitContext(state, PLAN, IDENTITY, "c1-ingest", "c1-ingest-n42",
                       {"machine_type": "c4-highcpu-16", "threads": "all"}, fail_task)  # fmt: skip


def clock() -> float:
    """A clock that never moves."""
    return 0.0


def test_a_finished_unit_is_recorded_last_and_skipped_by_a_rerun(tmp_path: Path) -> None:
    unit = context(tmp_path)
    entry = FileEntry("states/s6m1-rehearsal-20200916-a1/inputs/inputs.json", "0" * 64, 3)
    assert run_unit(unit, lambda: ([entry], {"rows": 3}), clock) == "done"
    record = read_json(unit.state.task_file(T4, 1, "c1-ingest"))
    assert (record["status"], record["rows"], record["attempt"]) == ("done", 3, 1)
    assert record["files"] == [entry.plain()]
    assert record["git_commit"] == IDENTITY.git_commit
    calls = []
    assert run_unit(unit, lambda: calls.append(1) or ([], {}), clock) == "skipped"
    assert calls == []


def test_a_failed_try_keeps_its_record_and_writes_one_alert_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unit = context(tmp_path)

    def work() -> tuple[list[FileEntry], dict[str, object]]:
        raise RuntimeError("a step stopped")

    with pytest.raises(RuntimeError, match="a step stopped"):
        run_unit(unit, work, clock)
    assert not unit.state.task_file(T4, 1, "c1-ingest").exists()
    failed = read_json(unit.state.failed_file(T4, 1, "c1-ingest", "c1-ingest-n42"))
    assert (failed["status"], failed["error_type"]) == ("failed", "RuntimeError")
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["hmrec_alert"] == "step_failed"


def test_a_task_id_gives_a_key_job_once_takes() -> None:
    assert try_key("o5-shard-t4", "-2279463577779699712") == "o5-shard-t4-n2279463577779699712"
    assert try_key("guard", "4638065449861382144") == "guard-4638065449861382144"
    assert try_key("guard", "{{$.pipeline_task_uuid}}").startswith("guard-unresolved-")
    for key in (try_key("c1-ingest", "-1"), try_key("c1-ingest", "1")):
        assert JOB_KEY_PATTERN.fullmatch(key)


def test_a_failure_is_injected_only_where_the_config_allows_it(tmp_path: Path) -> None:
    check_injection("", "s6m2-pipeline", ("s6m1-rehearsal",))
    check_injection("o5-shard:week", "s6m1-rehearsal", ("s6m1-rehearsal",))
    with pytest.raises(ValueError, match="only in"):
        check_injection("o5-shard:week", "s6m2-pipeline", ("s6m1-rehearsal",))
    with pytest.raises(ValueError, match="<task>:<step>"):
        check_injection("o5-shard", "s6m1-rehearsal", ("s6m1-rehearsal",))
    unit = context(tmp_path, "o5-shard:week")
    inject_after(unit, "o5-shard", "candidates")
    with pytest.raises(InjectedFailure, match="on purpose"):
        inject_after(unit, "o5-shard", "week")


def test_a_failure_injected_into_one_shard_leaves_the_others(tmp_path: Path) -> None:
    # v2-s6-m2: "<unit>:<step>" fails one shard's o5-shard; the smoke's state allows it, the
    # pipeline's does not (configs/v2/tick.yaml, failure_injection).
    allowed = ("s6m1-rehearsal", "s6m2-smoke")
    check_injection("o5-shard-s03:week", "s6m2-smoke", allowed)
    with pytest.raises(ValueError, match="only in"):
        check_injection("o5-shard-s03:week", "s6m2-pipeline", allowed)
    third = replace(context(tmp_path, "o5-shard-s03:week"), unit="o5-shard-s03")
    second = replace(third, unit="o5-shard-s02")
    inject_after(second, "o5-shard", "week")
    inject_after(third, "o5-shard", "candidates")
    with pytest.raises(InjectedFailure, match="o5-shard-s03 fails on purpose after week"):
        inject_after(third, "o5-shard", "week")


def test_every_try_writes_its_row_to_a_file_of_its_own(tmp_path: Path) -> None:
    # Tasks on different machines once appended to one tasks.csv through the bucket's mount and
    # one append failed ("Stale file handle"): each try's row is now a file no other task writes.
    unit = context(tmp_path)
    run_unit(unit, lambda: ([], {}), clock)
    other = replace(unit, unit="c2-evaluate", try_key="c2-evaluate-77")
    run_unit(other, lambda: ([], {}), clock)
    run_unit(unit, lambda: ([], {}), clock)
    names = sorted(path.name for path in (unit.state.results / TASK_ROWS_DIR).iterdir())
    assert names == [
        "2020-09-16-a1.c1-ingest-n42.done.csv",
        "2020-09-16-a1.c1-ingest-n42.skipped.csv",
        "2020-09-16-a1.c2-evaluate-77.done.csv",
    ]
    assert not (unit.state.results / "tasks.csv").exists()
    rows = task_rows(unit.state.results)
    assert sorted((row["unit"], row["status"]) for row in rows) == [
        ("c1-ingest", "done"), ("c1-ingest", "skipped"), ("c2-evaluate", "done")]  # fmt: skip
    with pytest.raises(FileExistsError):
        write_task_row(unit.state.results, rows[0], "c1-ingest-n42")
