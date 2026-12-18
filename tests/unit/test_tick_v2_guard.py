"""guard, the layout and the settings of the tick (v2-s6-m1, v2-s6-m2; docs/mlops_v2.md §6.3, §6.4).

Every case runs on a made-up pipeline state in a temporary folder, with configs/v2/tick.yaml as it
is committed: its rehearsal state ticks T4 (2020-09-16), then closes T4 at K (2020-09-23); the
full-customer states (m2) tick T4, then K. Every record is written by its real writer
(tick_v2_example.py): attempt.json by guard, task.json by task.run_unit, refused.json by
o8-publish's refuse, a release by manifest_of and move_pointer, withdrawn.json by the withdrawal.
"""

import inspect
import json
from datetime import date
from pathlib import Path

import pytest
from tick_v2_example import (
    IDENTITY,
    PIPELINE,
    SMOKE,
    finish_unit,
    publish_release,
    refuse_release,
    state_paths,
    tick_and_publish,
)

from hmrec.paths import get_paths
from hmrec.tick_v2.guard import (
    CLOSE_ONLY,
    FIRST_TASKS,
    NOTHING,
    OPEN,
    PLAN_ARGUMENT,
    RunIdentity,
    decide,
    decode_plan,
    encode_plan,
    plan_of,
    previous_release,
    release_work_state,
)
from hmrec.tick_v2.layout import PipelineState, StateNames, release_attempt, release_id
from hmrec.tick_v2.pointer import Who, withdraw
from hmrec.tick_v2.publish import manifest_of
from hmrec.tick_v2.records import read_json
from hmrec.tick_v2.settings import (
    TASKS,
    changed_frozen_files,
    check_frozen_files,
    load_tick_settings,
    parse_tick_settings,
)

SETTINGS = load_tick_settings(get_paths().tick_config_file)
STATE = "s6m1-rehearsal"
T4, K = date(2020, 9, 16), date(2020, 9, 23)


def state(tmp_path: Path, name: str = STATE) -> PipelineState:
    """A pipeline state in the made-up bucket (states/<name>)."""
    return PipelineState(state_paths(tmp_path, name).state_root)


def test_the_config_is_final_and_its_locks_are_the_files() -> None:
    assert tuple(SETTINGS.tasks) == TASKS
    assert SETTINGS.window == ("V4", "T1", "T2", "T3")
    assert SETTINGS.anchors_of(STATE) == (T4, K)
    assert SETTINGS.is_close_only(STATE, K) and not SETTINGS.is_close_only(STATE, T4)
    check_frozen_files(get_paths().project_root, SETTINGS)


def test_a_changed_lock_is_named(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.yaml").write_text("one\n", encoding="utf-8")
    assert changed_frozen_files(tmp_path, [("configs/a.yaml", "0" * 64), ("missing", "")]) == [
        "configs/a.yaml",
        "missing",
    ]


def test_a_draft_or_reordered_config_is_refused() -> None:
    raw = dict(SETTINGS.raw)
    with pytest.raises(ValueError, match="final form"):
        parse_tick_settings({**raw, "status": "draft"})
    tasks = dict(raw["tasks"])
    reordered = {"c1-ingest": tasks.pop("c1-ingest"), **tasks}
    with pytest.raises(ValueError, match="in that order"):
        parse_tick_settings({**raw, "tasks": reordered})


def test_the_names_next_to_a_pipeline_state() -> None:
    names = StateNames("states", STATE)
    assert names.pipeline_key() == "states/s6m1-rehearsal"
    assert names.bootstrap_key() == "states/s6m1-rehearsal-boot"
    assert names.work_key(T4, 1) == "states/s6m1-rehearsal-20200916-a1"
    assert StateNames("states", PIPELINE).check_key() == "states/s6m2-pipeline-check"
    with pytest.raises(ValueError, match="numbered from 1"):
        names.work_key(T4, 0)
    assert release_id(K, 2) == "2020-09-23-a2"


def test_the_first_run_opens_attempt_1_at_the_first_anchor(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    plan = decide(SETTINGS, STATE, pipeline, IDENTITY)
    assert (plan.anchor, plan.week, plan.attempt, plan.kind) == (T4, "T4", 1, OPEN)
    assert plan.first and plan.shards == ("T4",)
    assert plan.work_state == "states/s6m1-rehearsal-20200916-a1"
    record = json.loads(pipeline.attempt_file(T4, 1).read_text(encoding="utf-8"))
    assert (record["opened_by_run"], record["git_commit"]) == ("run-1", IDENTITY.git_commit)
    assert record["mode"] == "buyers"
    assert plan_of(json.loads(json.dumps(plan.plain()))) == plan
    # The plan travels as base64url: no double quote, space or backslash reaches a job's request.
    argument = encode_plan(plan)
    assert PLAN_ARGUMENT.fullmatch(argument) and '"' not in argument
    assert decode_plan(argument) == plan
    with pytest.raises(ValueError, match="base64url"):
        decode_plan(json.dumps(plan.plain()))


def test_the_plan_says_whether_this_run_opened_the_attempt(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    first = decide(SETTINGS, STATE, pipeline, IDENTITY)
    assert first.opened and first.decision() == "open: opened attempt 1"
    rerun = RunIdentity("run-2", *list(vars(IDENTITY).values())[1:])
    again = decide(SETTINGS, STATE, pipeline, rerun)
    assert not again.opened and again.decision() == "open: continues attempt 1"
    assert NOTHING.decision() == "nothing to do" and not NOTHING.opened
    assert decode_plan(encode_plan(again)) == again
    # A plan written before the field existed reads as one that continues.
    old = {key: value for key, value in first.plain().items() if key != "opened"}
    assert not plan_of(old).opened


def test_a_rerun_resumes_the_open_attempt_and_skips_finished_shards(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    plan = decide(SETTINGS, STATE, pipeline, IDENTITY)
    finish_unit(pipeline, plan, "o6-dcn-t4")
    plan = decide(SETTINGS, STATE, pipeline, RunIdentity("102", *list(vars(IDENTITY).values())[1:]))
    assert (plan.anchor, plan.attempt, plan.shards) == (T4, 1, ())


def test_a_full_customer_tick_runs_every_shard_whose_o6_has_not_finished(tmp_path: Path) -> None:
    smoke = state(tmp_path, SMOKE)
    plan = decide(SETTINGS, SMOKE, smoke, IDENTITY)
    assert (plan.anchor, plan.week, plan.shards) == (T4, "T4", ("S01", "S02", "S03", "S04", "S05"))
    assert read_json(smoke.attempt_file(T4, 1))["mode"] == "full-customer"
    finish_unit(smoke, plan, "o6-dcn-s02")
    finish_unit(smoke, plan, "o5-shard-s04")  # o5 done, o6 not: the shard still runs
    again = decide(SETTINGS, SMOKE, smoke, IDENTITY)
    assert (again.attempt, again.opened, again.shards) == (1, False, ("S01", "S03", "S04", "S05"))
    pipeline = decide(SETTINGS, PIPELINE, state(tmp_path, PIPELINE), IDENTITY)
    assert pipeline.shards == tuple(f"S{number:02d}" for number in range(1, 19))


def test_an_open_attempt_continues_only_with_its_code(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    decide(SETTINGS, STATE, pipeline, IDENTITY)
    other = RunIdentity("102", "b" * 40, IDENTITY.pipeline_digest, IDENTITY.gpu_digest)
    with pytest.raises(ValueError, match="continues only with it"):
        decide(SETTINGS, STATE, pipeline, other)


def test_a_refused_publish_makes_the_next_run_attempt_2(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    plan = decide(SETTINGS, STATE, pipeline, IDENTITY)
    refuse_release(tmp_path, SETTINGS, STATE, plan)
    plan = decide(SETTINGS, STATE, pipeline, IDENTITY)
    assert (plan.anchor, plan.attempt, plan.opened) == (T4, 2, True)
    assert plan.work_state.endswith("-20200916-a2")


def test_after_the_release_the_close_only_tick_then_nothing(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    tick_and_publish(tmp_path, SETTINGS, STATE)
    plan = decide(SETTINGS, STATE, pipeline, IDENTITY)
    assert (plan.anchor, plan.week, plan.kind, plan.first, plan.shards) == (
        K,
        "K",
        CLOSE_ONLY,
        False,
        (),
    )
    assert previous_release(pipeline, K) == "2020-09-16-a1"
    for task in FIRST_TASKS:
        finish_unit(pipeline, plan, task)
    assert decide(SETTINGS, STATE, pipeline, IDENTITY) == NOTHING


def test_a_withdrawn_release_is_not_a_previous_release(tmp_path: Path) -> None:
    pipeline = state(tmp_path, PIPELINE)
    tick_and_publish(tmp_path, SETTINGS, PIPELINE)
    tick_and_publish(tmp_path, SETTINGS, PIPELINE)
    later = date(2020, 9, 30)
    assert previous_release(pipeline, later) == "2020-09-23-a1"
    withdraw(pipeline, "2020-09-23-a1", "a made-up reason", Who("job-1", "b" * 40, False))
    assert previous_release(pipeline, later) == "2020-09-16-a1"


def test_the_previous_releases_work_state_is_read_from_its_attempt(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    for _ in range(2):  # attempts 1 and 2 are refused; attempt 3 publishes
        refuse_release(tmp_path, SETTINGS, STATE, decide(SETTINGS, STATE, pipeline, IDENTITY))
    made = publish_release(tmp_path, SETTINGS, STATE, decide(SETTINGS, STATE, pipeline, IDENTITY))
    assert made.release == "2020-09-16-a3"
    assert previous_release(pipeline, K) == "2020-09-16-a3"
    assert release_work_state(pipeline, "2020-09-16-a3") == "states/s6m1-rehearsal-20200916-a3"
    assert release_attempt("2020-09-16-a3") == (T4, 3)
    for wrong in ("2020-09-16", "2020-09-16-a0", "2020-09-16-a3/x"):
        with pytest.raises(ValueError, match="release id"):
            release_attempt(wrong)


def test_the_manifest_writer_names_no_work_state(tmp_path: Path) -> None:
    # The view takes the previous release's work state from its attempt's record, never from
    # its manifest; this keeps the two in step if the manifest's fields change.
    source = inspect.getsource(manifest_of)
    assert '"work_state"' not in source
    manifest = tick_and_publish(tmp_path, SETTINGS, PIPELINE).manifest
    assert "work_state" not in manifest and "work_state" not in manifest["release"]
