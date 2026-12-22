"""One task of the tick, from its arguments: a failure writes ONE alert line (v2-s6-m3).

The state is a made-up smoke state (tick_v2_example); each test makes the task fail at another
place. m4's alert policy matches the line step_failed, so a failure outside a unit (guard,
o7-decide, a plan that cannot be read) must write it too, and a unit's failure must not write two.
"""

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from tick_v2_example import (
    IDENTITY,
    SETTINGS,
    SMOKE,
    bucket_root,
    commit,
    pipeline_state,
    state_paths,
)

from hmrec.paths import get_paths
from hmrec.recall_diagnosis.context import V2Process
from hmrec.tick_v2 import job
from hmrec.tick_v2.guard import NOTHING, TickPlan, decide, encode_plan
from hmrec.tick_v2.job import TaskArgs, TaskContext, run_task
from hmrec.tick_v2.records import task_rows

T4 = date(2020, 9, 16)
TICK = {"anchor": "2020-09-16", "attempt": 1}


def smoke_context(tmp_path: Path) -> TaskContext:
    """A smoke state's context; its v2 process is missing, which only a view needs."""
    state, bucket = pipeline_state(tmp_path, SMOKE), bucket_root(tmp_path)
    return TaskContext(get_paths(), cast(V2Process, None), SETTINGS, SMOKE, state, bucket, IDENTITY)


def args_of(task: str, plan: str = "", shard: str = "") -> TaskArgs:
    """The arguments of one task of run-1."""
    return TaskArgs(task, plan, "run-1", "7", shard, "", ("sha256:1", "sha256:2"), "", "")


def failing_run(
    context: TaskContext, args: TaskArgs, monkeypatch: pytest.MonkeyPatch
) -> type[BaseException]:
    """Run the task, which must fail; the error's class."""
    monkeypatch.setattr(job, "task_context", lambda *_: context)
    with pytest.raises(Exception) as raised:
        run_task(context.project, {}, args, Path("scripts/v2_tick.py"))
    return raised.type


def alert_lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    """The alert lines the process wrote."""
    lines = [line for line in capsys.readouterr().out.splitlines() if "hmrec_alert" in line]
    return [json.loads(line) for line in lines]


def test_a_guard_that_fails_writes_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("HMREC_V2_MILESTONE", raising=False)
    # The smoke state is ticked by its own milestone's jobs only; this process has none.
    assert failing_run(smoke_context(tmp_path), args_of("guard"), monkeypatch) is ValueError
    (line,) = alert_lines(capsys)
    assert (line["hmrec_alert"], line["severity"], line["unit"], line["run"]) == (
        "step_failed", "ERROR", "guard", "run-1")  # fmt: skip
    assert str(line["message"]).startswith("guard failed: s6m2-smoke is ticked by v2-s6-m2's jobs")
    assert "anchor" not in line  # guard makes the plan: a guard that fails has none


@pytest.mark.parametrize("plan", ['{"anchor": 1}', "e30=", "WzFd"])
def test_a_plan_that_cannot_be_read_writes_one_line(
    plan: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Not base64url; base64url of {}; base64url of [1].
    failing_run(smoke_context(tmp_path), args_of("o5-shard", plan, "S03"), monkeypatch)
    (line,) = alert_lines(capsys)
    assert line["unit"] == "o5-shard-s03" and "anchor" not in line


def test_an_o7_decide_that_fails_writes_one_line_that_names_the_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context = smoke_context(tmp_path)
    plan = encode_plan(decide(SETTINGS, SMOKE, context.state, IDENTITY))
    # Its view needs a v2 process, and this one is missing.
    assert failing_run(context, args_of("o7-decide", plan), monkeypatch) is AttributeError
    (line,) = alert_lines(capsys)
    assert line["unit"] == "o7-decide" and TICK.items() <= line.items()
    assert task_rows(context.state.results) == []  # no unit, so no record: the line is all there is


def test_a_unit_that_fails_writes_its_line_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context = smoke_context(tmp_path)
    plan = encode_plan(decide(SETTINGS, SMOKE, context.state, IDENTITY))
    failing_run(context, args_of("c4-chain-r6", plan), monkeypatch)
    (line,) = alert_lines(capsys)
    assert line["unit"] == "c4-chain-r6" and TICK.items() <= line.items()
    # run_unit wrote it, with the try's record and row.
    assert context.state.failed_file(T4, 1, "c4-chain-r6", "c4-chain-r6-7").exists()
    assert [row["status"] for row in task_rows(context.state.results)] == ["failed"]


def test_a_run_with_nothing_to_do_runs_no_unit_and_writes_no_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context = smoke_context(tmp_path)
    monkeypatch.setattr(job, "task_context", lambda *_: context)
    nothing: TickPlan = NOTHING
    for task in ("c1-ingest", "o7-decide", "o8-publish"):
        assert run_task(context.project, {}, args_of(task, encode_plan(nothing)), Path("s")) == 0
    assert alert_lines(capsys) == []


def test_o4_ready_answers_in_every_run_and_is_no_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context = smoke_context(tmp_path)
    plan = decide(SETTINGS, SMOKE, context.state, IDENTITY)
    process = cast(V2Process, SimpleNamespace(paths=state_paths(tmp_path, SMOKE)))
    monkeypatch.setattr(job, "task_context", lambda *_: replace(context, process=process))
    answer = tmp_path / "outputs" / "o4-ready" / "answer"
    args = replace(args_of("o4-ready", encode_plan(plan)), output=str(answer))
    assert run_task(context.project, {}, args, Path("s")) == 0
    assert answer.read_text(encoding="utf-8") == "no"
    # The resumed run trained C: the same task answers again, from the attempt's work state.
    work = state_paths(tmp_path, plan.work_state)
    commit(work.final_test_dir("dcn_model", "T4"), {"model.pt": b"c"}, {"week": "T4"})
    assert run_task(context.project, {}, args, Path("s")) == 0
    assert answer.read_text(encoding="utf-8") == "yes"
    assert alert_lines(capsys) == [] and task_rows(context.state.results) == []
