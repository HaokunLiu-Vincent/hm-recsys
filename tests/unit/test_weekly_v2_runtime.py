"""Tests for the v2 runtime in the weekly pipeline (torch side; docs/proposal.md §7).

What is tested: with the v2 setting in the environment, the tick's base config
carries the thread count and the memory line of the v2 runtime, the thread count
reaches torch and the R5 fit, a step records its runtime in step.json (with the
CPU quota and where the thread count came from: the setting, the quota or the
affinity mask), and a
tick writes one row per tick to {state}/results/v2_runtime.csv; a v2 tick refuses
every state that is not a v2 state root. Without the setting nothing changes
(the other tests of the pipeline run without it).

Layout of the tests: the workspace (a copy of configs/) is {tmp}/repo; the v2
bucket as the job sees it is {tmp}/gcs/v2-bucket with the inputs under inputs/
and the state under states/<name>/ or scratch/<name>/.

Every test runs twice: as this process is, and as in a container image (the
variable HMREC_IMAGE_GIT_COMMIT set). Inside an image a reader of the platform
fields verifies the image's code tree under the project root, and the workspace
is not the image's code; CI runs this file inside the image, so the second run
finds such a reader on the laptop too (CI run of 2026-12-01, docs/decisions.md).
"""

import json
from pathlib import Path

import pytest
import torch
from run_manifest_example import TORCH_PLATFORM
from weekly_example import STAMP, V1, FakeSteps, build_workspace, patch_driver_environment

from hmrec import v2_runtime
from hmrec.csv_records import read_rows
from hmrec.git_state import IMAGE_COMMIT_VARIABLE
from hmrec.locks import load_channels_lock
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    ProjectPaths,
    tick_root_paths,
)
from hmrec.recall.build import build_statistical_channel
from hmrec.recall.r5_wals import WalsChannel
from hmrec.run_manifest import EVAL_MODE, StepRecord
from hmrec.v2_runtime import (
    ALL_CPUS,
    IMAGE_DIGEST_VARIABLE,
    MACHINE_TYPE_VARIABLE,
    SOURCE_AFFINITY,
    SOURCE_CGROUP_V2,
    SOURCE_SETTING,
    THREADS_VARIABLE,
    CpuQuota,
    ProcessResources,
)
from hmrec.weekly import context as context_module
from hmrec.weekly import recall_steps
from hmrec.weekly.context import RUNTIME_KEY, load_tick_context, step_record_json
from hmrec.weekly.driver import V2_RUNTIME_COLUMNS, V2_RUNTIME_TABLE, run_tick
from hmrec.weekly.steps import step_by_name

DIGEST = "sha256:" + "cd" * 32
V2_SETTING = {
    THREADS_VARIABLE: "2",
    MACHINE_TYPE_VARIABLE: "c4-highcpu-16",
    IMAGE_DIGEST_VARIABLE: DIGEST,
}


# The commit an image of the simulated run would carry (any full hash will do).
SIMULATED_IMAGE_COMMIT = "0" * 40


def _step_record(name: str, seconds: float, detail: str, repo_root: Path) -> StepRecord:
    """A step record as a step of this process would write it, with fixed platform fields."""
    return StepRecord(name, "done", seconds, 0.5, TORCH_PLATFORM, detail)


@pytest.fixture(params=["this process", "as in an image"])
def paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> ProjectPaths:
    """The workspace, with its inputs moved to {tmp}/gcs/v2-bucket/inputs/.

    The readers that need a real repository or image are replaced (they are tested
    on their own): the two of the driver (patch_driver_environment) and the record
    of a step, whose platform fields hold the code-tree hash of the image.
    """
    if request.param == "as in an image":
        monkeypatch.setenv(IMAGE_COMMIT_VARIABLE, SIMULATED_IMAGE_COMMIT)
    patch_driver_environment(monkeypatch)
    monkeypatch.setattr(context_module, "step_record_of_this_process", _step_record)
    return build_workspace(tmp_path / "repo")


def _bucket(tmp_path: Path) -> Path:
    return tmp_path / "gcs" / "v2-bucket"


def _v2_paths(paths: ProjectPaths, state_root: Path) -> ProjectPaths:
    """The tick's paths with the inputs and the state in the bucket (as a v2 job has them)."""
    inputs = state_root.parent.parent / "inputs"
    if not inputs.exists():
        inputs.mkdir(parents=True)
        paths.data_root.rename(inputs / "data")
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(inputs),
        PIPELINE_STATE_ROOT_VARIABLE: str(state_root),
    }
    return tick_root_paths(paths, environment, calibration=False)


def test_a_v2_tick_runs_with_the_thread_count_and_the_memory_line_of_its_runtime(
    paths: ProjectPaths, tmp_path: Path
) -> None:
    v2_paths = _v2_paths(paths, _bucket(tmp_path) / "states" / "bench-16")
    plain = load_tick_context(v2_paths, V1, EVAL_MODE, "run", STAMP, environment={})
    assert plain.v2_runtime is None
    assert (plain.base.num_threads, plain.base.memory.limit_gb) == (6, 12.0)
    context = load_tick_context(v2_paths, V1, EVAL_MODE, "run", STAMP, environment=V2_SETTING)
    runtime = context.v2_runtime
    assert runtime is not None and runtime.machine_type == "c4-highcpu-16"
    assert (context.base.num_threads, context.base.memory.limit_gb) == (2, 25.0)
    assert context.base.chunking == plain.base.chunking


def test_a_v2_tick_refuses_every_state_that_is_not_a_v2_state_root(
    paths: ProjectPaths, tmp_path: Path
) -> None:
    # The state of stage 3 in the repository (no state root in the environment).
    with pytest.raises(ValueError, match="outside the repository"):
        load_tick_context(paths, V1, EVAL_MODE, "run", STAMP, environment=V2_SETTING)
    # A state root of the bucket that is not inside states/ or scratch/.
    elsewhere = _v2_paths(paths, _bucket(tmp_path) / "pipeline" / "x")
    with pytest.raises(ValueError, match="directly inside one of"):
        load_tick_context(elsewhere, V1, EVAL_MODE, "run", STAMP, environment=V2_SETTING)
    # A calibration tick (stage 3) is not run by a v2 process.
    calibration = tick_root_paths(paths, {}, calibration=True)
    with pytest.raises(ValueError, match="calibration tick"):
        load_tick_context(calibration, V1, EVAL_MODE, "run", STAMP, environment=V2_SETTING)


def test_the_thread_count_reaches_torch_and_the_r5_fit(
    paths: ProjectPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v2_paths = _v2_paths(paths, _bucket(tmp_path) / "scratch" / "smoke")
    context = load_tick_context(v2_paths, V1, EVAL_MODE, "run", STAMP, environment=V2_SETTING)
    # torch: the recall setup of every recall step (its loaders are not needed here).
    monkeypatch.setattr(recall_steps, "load_locked_recall", lambda view: None)
    monkeypatch.setattr(recall_steps, "load_shared_tables", lambda view, preprocess: None)
    before = torch.get_num_threads()
    try:
        recall_steps.load_recall_setup(context)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)
    # implicit: the R5 channel of the lock, built with the tick's base config.
    raw = load_channels_lock(v2_paths.channels_lock_file).channels["r5_wals"].config
    channel = build_statistical_channel("r5_wals", raw, context.base)
    assert isinstance(channel, WalsChannel) and channel.num_threads == 2


def test_a_step_of_a_v2_tick_records_its_runtime_and_a_step_of_stage_3_does_not(
    paths: ProjectPaths, tmp_path: Path
) -> None:
    v2_paths = _v2_paths(paths, _bucket(tmp_path) / "scratch" / "smoke")
    context = load_tick_context(v2_paths, V1, EVAL_MODE, "run", STAMP, environment=V2_SETTING)
    step = step_by_name("C1_ingest", context.tick, context.closing, EVAL_MODE)
    record = step_record_json(context, step, 1.0, "detail", [], [])
    runtime = record[RUNTIME_KEY]
    assert runtime["machine_type"] == "c4-highcpu-16" and runtime["num_threads"] == "2"
    assert runtime["image_digest"] == DIGEST and runtime["memory_limit_gb"] == "25.0"
    assert runtime["thread_source"] == SOURCE_SETTING
    plain = load_tick_context(v2_paths, V1, EVAL_MODE, "run", STAMP, environment={})
    assert RUNTIME_KEY not in step_record_json(plain, step, 1.0, "detail", [], [])
    json.dumps(record)  # the record is written as JSON


def _c4_machine(cpu_quota: CpuQuota | None) -> ProcessResources:
    """What a process sees on c4-highcpu-16 (smoke test of v2-s1-m0), with a given quota."""
    return ProcessResources(
        logical_cpus=16, usable_cpus=16, cpu_quota=cpu_quota, memory_total_gb=31.34
    )


def test_a_step_records_where_its_thread_count_came_from(
    paths: ProjectPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v2_paths = _v2_paths(paths, _bucket(tmp_path) / "scratch" / "smoke")
    step_in = {"setting": V2_SETTING, "default": {**V2_SETTING, THREADS_VARIABLE: ALL_CPUS}}
    # (quota, setting) -> (num_threads, thread_source, cpu_quota) of the record.
    cases = {
        (13.0, "default"): ("13", SOURCE_CGROUP_V2, "13.0"),
        (13.0, "setting"): ("2", SOURCE_SETTING, "13.0"),
        (None, "default"): ("16", SOURCE_AFFINITY, "none"),
    }
    for (quota, setting), expected in cases.items():
        cpu_quota = None if quota is None else CpuQuota(quota, SOURCE_CGROUP_V2)
        machine = _c4_machine(cpu_quota)
        monkeypatch.setattr(v2_runtime, "read_process_resources", lambda machine=machine: machine)
        environment = step_in[setting]
        context = load_tick_context(v2_paths, V1, EVAL_MODE, "run", STAMP, environment=environment)
        assert context.base.num_threads == int(expected[0])
        step = step_by_name("C1_ingest", context.tick, context.closing, EVAL_MODE)
        runtime = step_record_json(context, step, 1.0, "detail", [], [])[RUNTIME_KEY]
        assert (runtime["num_threads"], runtime["thread_source"], runtime["cpu_quota"]) == expected
        assert runtime["thread_setting"] == environment[THREADS_VARIABLE]


def test_a_v2_tick_appends_what_it_ran_on_to_its_own_state(
    paths: ProjectPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _bucket(tmp_path) / "states" / "bench-16"
    v2_paths = _v2_paths(paths, state)
    for name, value in V2_SETTING.items():
        monkeypatch.setenv(name, value)
    result = run_tick(v2_paths, V1, EVAL_MODE, FakeSteps(v2_paths), STAMP)
    assert result.succeeded
    rows = read_rows(state / "results" / f"{V2_RUNTIME_TABLE}.csv", V2_RUNTIME_COLUMNS)
    assert len(rows) == 1
    row = rows[0]
    assert (row["run_id"], row["tick_anchor"], row["status"]) == (
        "2020-07-29-eval-a1",
        "2020-07-29",
        "succeeded",
    )
    assert (row["machine_type"], row["thread_setting"], row["num_threads"]) == (
        "c4-highcpu-16",
        "2",
        "2",
    )
    assert row["image_digest"] == DIGEST and row["thread_source"] == SOURCE_SETTING
    assert float(row["max_process_rss_gb"]) == result.manifest.max_process_rss_gb
    # Nothing was written into the repository.
    assert not paths.pipeline_state_dir.exists() and not paths.replay_results_dir.exists()


def test_a_tick_of_stage_3_writes_no_v2_runtime_table(paths: ProjectPaths, tmp_path: Path) -> None:
    state = tmp_path / "mount" / "pipeline"
    stage3 = _v2_paths(paths, state)
    result = run_tick(stage3, V1, EVAL_MODE, FakeSteps(stage3), STAMP)
    assert result.succeeded
    assert not (state / "results" / f"{V2_RUNTIME_TABLE}.csv").exists()
