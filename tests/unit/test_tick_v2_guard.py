"""guard, the layout and the settings of the tick (v2-s6-m1; docs/mlops_v2.md §6.3, §6.4).

Every case runs on a made-up pipeline state in a temporary folder, with configs/v2/tick.yaml as it
is committed: its rehearsal state ticks T4 (2020-09-16), then closes T4 at K (2020-09-23).
"""

import inspect
import json
from datetime import date
from pathlib import Path

import pytest

from hmrec.paths import get_paths
from hmrec.tick_v2.guard import (
    CLOSE_ONLY,
    FIRST_TASKS,
    NOTHING,
    OPEN,
    PLAN_ARGUMENT,
    REFUSED_FILE,
    RunIdentity,
    decide,
    decode_plan,
    encode_plan,
    plan_of,
    previous_release,
    release_work_state,
)
from hmrec.tick_v2.layout import PipelineState, StateNames, release_attempt, release_id
from hmrec.tick_v2.publish import manifest_of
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
IDENTITY = RunIdentity("101", "a" * 40, "sha256:" + "1" * 64, "sha256:" + "2" * 64)


def state(tmp_path: Path) -> PipelineState:
    """A pipeline state in a temporary folder (states/s6m1-rehearsal)."""
    return PipelineState(tmp_path / "states" / STATE)


def publish(pipeline: PipelineState, anchor: date, attempt: int, work_state: str) -> None:
    """A made-up release: its attempt's record, which names the work state, and a manifest.

    The manifest holds the writer's release block only (hmrec.tick_v2.publish.manifest_of
    writes no work state: the K tick of v2-s6-m1 stopped reading one from it).
    """
    attempt_file = pipeline.attempt_file(anchor, attempt)
    if not attempt_file.exists():  # a test that ran guard first keeps guard's record
        attempt_file.parent.mkdir(parents=True)
        attempt_file.write_text(
            json.dumps(
                {"anchor": anchor.isoformat(), "attempt": attempt, "work_state": work_state}
            ),
            encoding="utf-8",
        )
    release = release_id(anchor, attempt)
    manifest = pipeline.manifest_file(release)
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"release": {"id": release}}), encoding="utf-8")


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
    assert (record["opened_by_run"], record["git_commit"]) == ("101", IDENTITY.git_commit)
    assert plan_of(json.loads(json.dumps(plan.plain()))) == plan
    # The plan travels as base64url: no double quote, space or backslash reaches a job's request.
    argument = encode_plan(plan)
    assert PLAN_ARGUMENT.fullmatch(argument) and '"' not in argument
    assert decode_plan(argument) == plan
    with pytest.raises(ValueError, match="base64url"):
        decode_plan(json.dumps(plan.plain()))


def test_a_rerun_resumes_the_open_attempt_and_skips_finished_shards(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    decide(SETTINGS, STATE, pipeline, IDENTITY)
    shard_record = pipeline.task_file(T4, 1, "o6-dcn-t4")
    shard_record.parent.mkdir(parents=True)
    shard_record.write_text("{}", encoding="utf-8")
    plan = decide(SETTINGS, STATE, pipeline, RunIdentity("102", *list(vars(IDENTITY).values())[1:]))
    assert (plan.anchor, plan.attempt, plan.shards) == (T4, 1, ())


def test_an_open_attempt_continues_only_with_its_code(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    decide(SETTINGS, STATE, pipeline, IDENTITY)
    other = RunIdentity("102", "b" * 40, IDENTITY.pipeline_digest, IDENTITY.gpu_digest)
    with pytest.raises(ValueError, match="continues only with it"):
        decide(SETTINGS, STATE, pipeline, other)


def test_a_refused_publish_makes_the_next_run_attempt_2(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    decide(SETTINGS, STATE, pipeline, IDENTITY)
    (pipeline.attempt_dir(T4, 1) / REFUSED_FILE).write_text("{}", encoding="utf-8")
    plan = decide(SETTINGS, STATE, pipeline, IDENTITY)
    assert (plan.anchor, plan.attempt) == (T4, 2)
    assert plan.work_state.endswith("-20200916-a2")


def test_after_the_release_the_close_only_tick_then_nothing(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    decide(SETTINGS, STATE, pipeline, IDENTITY)
    publish(pipeline, T4, 1, "states/s6m1-rehearsal-20200916-a1")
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
        record = pipeline.task_file(K, 1, task)
        record.parent.mkdir(parents=True)
        record.write_text("{}", encoding="utf-8")
    assert decide(SETTINGS, STATE, pipeline, IDENTITY) == NOTHING


def test_a_withdrawn_release_is_not_a_previous_release(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    publish(pipeline, T4, 1, "states/s6m1-rehearsal-20200916-a1")
    (pipeline.release_dir("2020-09-16-a1") / "withdrawn.json").write_text("{}", encoding="utf-8")
    assert previous_release(pipeline, K) is None


def test_the_previous_releases_work_state_is_read_from_its_attempt(tmp_path: Path) -> None:
    pipeline = state(tmp_path)
    publish(pipeline, T4, 3, "states/s6m1-rehearsal-20200916-a3")
    assert previous_release(pipeline, K) == "2020-09-16-a3"
    assert release_work_state(pipeline, "2020-09-16-a3") == "states/s6m1-rehearsal-20200916-a3"
    assert release_attempt("2020-09-16-a3") == (T4, 3)
    for wrong in ("2020-09-16", "2020-09-16-a0", "2020-09-16-a3/x"):
        with pytest.raises(ValueError, match="release id"):
            release_attempt(wrong)


def test_the_manifest_writer_names_no_work_state() -> None:
    # The view takes the previous release's work state from its attempt's record, never from
    # its manifest; this keeps the two in step if the manifest's fields change.
    source = inspect.getsource(manifest_of)
    assert '"work_state"' not in source
