"""A try the platform killed is found and recorded by the next run's guard (v2-s6-m3, part B4).

A killed try is made here as the platform makes it: the real runner wrote its start record
(hmrec.tick_v2.task.write_start) and nothing after it. Every other try goes through run_unit.
"""

import json
import logging
import shutil
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from tick_v2_example import (
    IDENTITY,
    PIPELINE,
    RUNTIME,
    SETTINGS,
    T4,
    bucket_root,
    finish_unit,
    pipeline_state,
)

from hmrec.csv_records import read_rows
from hmrec.paths import ProjectPaths, get_paths
from hmrec.recall_diagnosis.context import V2Process
from hmrec.tick_v2.bootstrap import BOOTSTRAP_RECORD
from hmrec.tick_v2.guard import TickPlan, decide
from hmrec.tick_v2.job import TaskArgs, TaskContext, run_guard
from hmrec.tick_v2.layout import PipelineState, StateNames
from hmrec.tick_v2.records import (
    KILLED,
    TICK_COLUMNS,
    TICKS_TABLE,
    read_json,
    task_row_file,
    task_rows,
    write_new_json,
)
from hmrec.tick_v2.score_limits import Limits, document, limits_path, write_limits
from hmrec.tick_v2.score_sources import read_definitions
from hmrec.tick_v2.task import UnitContext, run_unit, stopped_record, write_start
from hmrec.tick_v2.tries import complete_tries
from hmrec.v2_runtime import MILESTONE_VARIABLE

NEXT_RUN = "run-2"


def unit_of(state: PipelineState, plan: TickPlan, unit: str, key: str) -> UnitContext:
    """One try of a unit of the plan's attempt."""
    return UnitContext(state, plan, IDENTITY, unit, key, RUNTIME, "")


def opened(tmp_path: Path) -> tuple[PipelineState, TickPlan]:
    """The pipeline's T4 tick, opened by guard."""
    state = pipeline_state(tmp_path, PIPELINE)
    return state, decide(SETTINGS, PIPELINE, state, IDENTITY)


def rows_of(state: PipelineState, unit: str) -> list[tuple[str, str, str]]:
    """(status, run, seconds) of the unit's rows."""
    return [(row["status"], row["run"], row["seconds"]) for row in task_rows(state.results)
            if row["unit"] == unit]  # fmt: skip


def test_a_try_is_recorded_before_its_work_runs(tmp_path: Path) -> None:
    state, plan = opened(tmp_path)
    seen: list[str] = []

    def work() -> tuple[list, dict]:
        seen.extend(path.name for path in state.started_files(T4, 1))
        return [], {}

    run_unit(unit_of(state, plan, "c1-ingest", "c1-ingest-7"), work, lambda: 0.0)
    assert seen == ["c1-ingest.c1-ingest-7.json"]
    start = read_json(state.started_file(T4, 1, "c1-ingest", "c1-ingest-7"))
    assert (start["unit"], start["run"], start["machine_type"]) == (
        "c1-ingest", "run-1", "c4-highcpu-16")  # fmt: skip
    # A finished unit that is skipped starts nothing.
    finish_unit(state, plan, "c1-ingest")
    assert len(state.started_files(T4, 1)) == 1


def test_a_killed_try_is_recorded_once(tmp_path: Path) -> None:
    state, plan = opened(tmp_path)
    finish_unit(state, plan, "c1-ingest")
    write_start(unit_of(state, plan, "c3-samples", "c3-samples-9"))
    assert complete_tries(state, T4, NEXT_RUN) == ["c3-samples-9: killed"]
    record = read_json(state.failed_file(T4, 1, "c3-samples", "c3-samples-9"))
    assert (record["status"], record["run"], record["found_by_run"]) == (KILLED, "run-1", NEXT_RUN)
    assert record["started_at_utc"] and "stopped by the platform" in record["error"]
    # Its row names the run that started it; its seconds are not known.
    assert rows_of(state, "c3-samples") == [(KILLED, "run-1", "")]
    assert complete_tries(state, T4, "run-3") == []
    assert len(rows_of(state, "c3-samples")) == 1
    # The unit is not finished: the next run runs it.
    assert not state.task_file(T4, 1, "c3-samples").exists()
    finish_unit(state, plan, "c3-samples")
    assert [status for status, _, _ in rows_of(state, "c3-samples")] == [KILLED, "done"]


def test_a_try_that_ended_without_its_row_gets_the_row_of_its_end(tmp_path: Path) -> None:
    # The platform can stop a task between its record and its row (two writes).
    state, plan = opened(tmp_path)
    done, failed = (unit_of(state, plan, "c1-ingest", "c1-ingest-1"),
                    unit_of(state, plan, "c4-chain-r6", "c4-chain-r6-2"))  # fmt: skip
    ticks = iter([10.0, 13.5, 20.0, 22.0])
    run_unit(done, lambda: ([], {}), lambda: next(ticks))

    def work() -> tuple[list, dict]:
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        run_unit(failed, work, lambda: next(ticks))
    for context, status in ((done, "done"), (failed, "failed")):
        row = {"anchor": T4.isoformat(), "attempt": "1", "unit": context.unit, "status": status}
        task_row_file(state.results, row, context.try_key).unlink()
    assert complete_tries(state, T4, NEXT_RUN) == ["c1-ingest-1: done", "c4-chain-r6-2: failed"]
    assert rows_of(state, "c1-ingest") == [("done", "run-1", "3.5")]
    assert rows_of(state, "c4-chain-r6") == [("failed", "run-1", "2.0")]


def test_a_killed_try_without_its_row_gets_it_from_its_record(tmp_path: Path) -> None:
    # Two records say "killed": the try's own (it was asked to stop and had time for the record,
    # not for the row), and an earlier guard's (stopped between its two writes; no seconds known).
    state, plan = opened(tmp_path)
    asked, silent = (unit_of(state, plan, "o3-lgb", "o3-lgb-3"),
                     unit_of(state, plan, "o4-dcn", "o4-dcn-4"))  # fmt: skip
    for context in (asked, silent):
        write_start(context)
    stopped_record(asked, 12.0)
    assert complete_tries(state, T4, NEXT_RUN) == ["o4-dcn-4: killed"]
    for context in (asked, silent):
        row = {"anchor": T4.isoformat(), "attempt": "1", "unit": context.unit, "status": KILLED}
        task_row_file(state.results, row, context.try_key).unlink()
    assert complete_tries(state, T4, "run-3") == ["o3-lgb-3: killed", "o4-dcn-4: killed"]
    assert rows_of(state, "o3-lgb") == [(KILLED, "run-1", "12.0")]
    assert rows_of(state, "o4-dcn") == [(KILLED, "run-1", "")]


def test_a_unit_finished_by_a_later_try_does_not_hide_the_killed_one(tmp_path: Path) -> None:
    state, plan = opened(tmp_path)
    write_start(unit_of(state, plan, "o4-dcn", "o4-dcn-5"))
    finish_unit(state, plan, "o4-dcn")
    assert complete_tries(state, T4, NEXT_RUN) == ["o4-dcn-5: killed"]


def test_an_attempt_without_start_records_has_no_tries_to_complete(tmp_path: Path) -> None:
    # The states of m1 and m2 were written before v2-s6-m3: no .started folder.
    state, plan = opened(tmp_path)
    finish_unit(state, plan, "c1-ingest")
    shutil.rmtree(state.started_files(T4, 1)[0].parent)
    assert complete_tries(state, T4, NEXT_RUN) == []


# ---------------------------------------------------------------- guard


def project_of(tmp_path: Path) -> ProjectPaths:
    """A project root of its own that holds the definitions of the score sources, and no limits."""
    real = get_paths()
    root = tmp_path / "project"
    (root / "configs" / "v2").mkdir(parents=True)
    paths = replace(real, project_root=root)
    shutil.copyfile(real.score_sources_config_file, paths.score_sources_config_file)
    return paths


def guard_context(tmp_path: Path, project: ProjectPaths) -> TaskContext:
    """The context of a second run's guard on the made-up bucket (it reads no v2 process)."""
    identity = replace(IDENTITY, run=NEXT_RUN)
    return TaskContext(project, cast(V2Process, None), SETTINGS, PIPELINE,
                       pipeline_state(tmp_path, PIPELINE), bucket_root(tmp_path),
                       identity)  # fmt: skip


def test_guard_refuses_a_job_of_another_milestone_than_the_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # v2-s6-m3 runs nothing on states/s6m2-pipeline (the user's task of 2026-12-22).
    state, _ = opened(tmp_path)
    context = guard_context(tmp_path, project_of(tmp_path))
    args = TaskArgs("guard", "", NEXT_RUN, "1", "", "", ("", ""), "", "")
    for milestone in ("v2-s6-m3", ""):
        monkeypatch.setenv(MILESTONE_VARIABLE, milestone)
        with pytest.raises(ValueError, match="s6m2-pipeline is ticked by v2-s6-m2's jobs, not"):
            run_guard(context, args)
    assert read_rows(state.results / TICKS_TABLE, TICK_COLUMNS) == []


def test_guard_completes_the_killed_tries_and_refuses_without_the_limits(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(MILESTONE_VARIABLE, "v2-s6-m2")  # the state's milestone
    state, plan = opened(tmp_path)
    write_start(unit_of(state, plan, "c3-samples", "c3-samples-9"))
    names = StateNames(SETTINGS.state_folder, PIPELINE)
    write_new_json(bucket_root(tmp_path) / names.bootstrap_key() / BOOTSTRAP_RECORD, {"files": []})
    project = project_of(tmp_path)
    context = guard_context(tmp_path, project)
    outputs = tuple(str(tmp_path / "outputs" / name) for name in ("shards", "opens", "ticks"))
    args = TaskArgs("guard", "", NEXT_RUN, "1", "", "", ("", ""), str(tmp_path / "outputs/plan"),
                    "", (outputs[0], outputs[1], outputs[2]))  # fmt: skip
    # The limits are computed from the history and committed before a tick: without them, no tick.
    with pytest.raises(FileNotFoundError, match="score_source_limits.yaml is not written"):
        run_guard(context, args)
    assert read_rows(state.results / TICKS_TABLE, TICK_COLUMNS) == []
    assert rows_of(state, "c3-samples") == []

    definitions = read_definitions(project)
    content = document(Limits({}, {}, {}, "T3", {}), project.project_root, [])
    write_limits(limits_path(project, definitions), content)
    with caplog.at_level(logging.INFO, logger="hmrec"):
        again = run_guard(context, args)
    assert (again.attempt, again.opened) == (1, False)
    assert rows_of(state, "c3-samples") == [(KILLED, "run-1", "")]
    assert "tries completed ['c3-samples-9: killed']" in caplog.text
    assert json.loads(Path(outputs[0]).read_text()) == list(plan.shards)
    assert (Path(outputs[1]).read_text(), Path(outputs[2]).read_text()) == ("yes", "yes")
