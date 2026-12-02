"""A close-only tick of a v2 state (hmrec.weekly.driver, close_only=True; v2-s1-m1).

The tick at V2's anchor closes V1 (C1-C4) and does NOT open V2: no query list of V2, so
no answer of V2 is read, and nothing is published. It is how part A evaluates V4 at
T1's anchor without reading T1. The steps are FakeSteps (weekly_example); the state
lies in {tmp}/gcs/v2-bucket/states/<name>/ as in a v2 job.
"""

import json
from pathlib import Path

import pytest
from run_manifest_example import TORCH_PLATFORM
from weekly_example import STAMP, V1, V2, V3, FakeSteps, build_workspace, patch_driver_environment

from hmrec.csv_records import read_rows
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    ProjectPaths,
    StateLayout,
    tick_root_paths,
)
from hmrec.run_manifest import EVAL_MODE, StepRecord
from hmrec.v2_runtime import IMAGE_DIGEST_VARIABLE, MACHINE_TYPE_VARIABLE, THREADS_VARIABLE
from hmrec.weekly import context as context_module
from hmrec.weekly.driver import (
    CLOSE_ONLY_MARK,
    CLOSE_ONLY_METRIC,
    LABEL_ACCESS_COLUMNS,
    run_tick,
)
from hmrec.weekly.steps import C1_INGEST, C2_EVALUATE, C3_SAMPLE, C4_FINE_TUNE, O1_QUERIES

V2_SETTING = {
    THREADS_VARIABLE: "2",
    MACHINE_TYPE_VARIABLE: "c4-highcpu-16",
    IMAGE_DIGEST_VARIABLE: "sha256:" + "cd" * 32,
}


def _step_record(name: str, seconds: float, detail: str, repo_root: Path) -> StepRecord:
    """A step record with fixed platform fields (they are tested on their own)."""
    return StepRecord(name, "done", seconds, 0.5, TORCH_PLATFORM, detail)


@pytest.fixture
def v2_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ProjectPaths:
    """A workspace whose inputs and state lie in the v2 bucket, with the v2 setting."""
    patch_driver_environment(monkeypatch)
    monkeypatch.setattr(context_module, "step_record_of_this_process", _step_record)
    paths = build_workspace(tmp_path / "repo")
    bucket = tmp_path / "gcs" / "v2-bucket"
    (bucket / "inputs").mkdir(parents=True)
    paths.data_root.rename(bucket / "inputs" / "data")
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "states" / "baseline"),
    }
    for name, value in V2_SETTING.items():
        monkeypatch.setenv(name, value)
    return tick_root_paths(paths, environment, calibration=False)


def test_a_close_only_tick_closes_the_week_before_and_opens_nothing(
    v2_paths: ProjectPaths,
) -> None:
    assert run_tick(v2_paths, V1, EVAL_MODE, FakeSteps(v2_paths), STAMP).succeeded
    result = run_tick(v2_paths, V2, EVAL_MODE, FakeSteps(v2_paths), STAMP, close_only=True)
    assert result.succeeded
    manifest = result.manifest
    assert [step.name for step in manifest.steps] == [
        C1_INGEST,
        C2_EVALUATE,
        C3_SAMPLE,
        C4_FINE_TUNE,
    ]
    assert any(metric.name == CLOSE_ONLY_METRIC for metric in manifest.metrics)
    layout = StateLayout(v2_paths.pipeline_state_dir)
    # V1 is closed; V2 was not opened and not published: the pointer is still V1's.
    assert layout.closed_file(V1).is_file()
    current = json.loads(layout.current_file.read_text(encoding="utf-8"))
    assert current["anchor"] == V1.isoformat()
    tick = json.loads((layout.week_dir(V2) / "tick.json").read_text(encoding="utf-8"))
    assert tick["mode"] == CLOSE_ONLY_MARK
    # Answers read: V1's query list (tick V1), V1's labels (C2, C3). Nothing of V2.
    table = v2_paths.replay_table_file("label_access")
    rows = read_rows(table, LABEL_ACCESS_COLUMNS)
    assert [(row["step"], row["week"]) for row in rows] == [
        (O1_QUERIES, "V1"),
        (C2_EVALUATE, "V1"),
        (C3_SAMPLE, "V1"),
    ]
    # The state ends there: the full tick of V2 is refused, and so is the next week.
    with pytest.raises(RuntimeError, match="started in mode 'close-only'"):
        run_tick(v2_paths, V2, EVAL_MODE, FakeSteps(v2_paths), STAMP)
    with pytest.raises(RuntimeError):
        run_tick(v2_paths, V3, EVAL_MODE, FakeSteps(v2_paths), STAMP)


def test_close_only_is_refused_without_a_week_to_close_or_outside_v2(
    v2_paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="no week to close"):
        run_tick(v2_paths, V1, EVAL_MODE, FakeSteps(v2_paths), STAMP, close_only=True)
    assert run_tick(v2_paths, V1, EVAL_MODE, FakeSteps(v2_paths), STAMP).succeeded
    for name in V2_SETTING:
        monkeypatch.delenv(name)
    with pytest.raises(RuntimeError, match="only a v2 tick"):
        run_tick(v2_paths, V2, EVAL_MODE, FakeSteps(v2_paths), STAMP, close_only=True)
