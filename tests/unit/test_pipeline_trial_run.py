"""One task of the trial: its unit, key, dispatch, output and log lines (v2-s6-m0)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hmrec.job_once import JOB_KEY_PATTERN
from hmrec.paths import get_paths
from hmrec.pipeline_trial.run import (
    NOT_SET,
    attempt_key,
    failure_line,
    outcome_line,
    process_fields,
    run_task,
    unit_of,
    write_output,
)
from hmrec.pipeline_trial.settings import load_trial_settings
from hmrec.pipeline_trial.state import has_marker, marker_file, read_json
from hmrec.pipeline_trial.tasks import STATUS_DONE, Attempt, FailureOnPurpose, Outcome
from hmrec.v2_runtime import V2Runtime

TASK_UUID = "0f2c6a1e-3b4d-4c5e-8f60-123456789abc"
SETTINGS = load_trial_settings(get_paths().orchestrator_trial_config_file)


def attempt(state: Path, task: str, item: str = "") -> Attempt:
    unit = unit_of(task, item)
    key, _ = attempt_key(unit, TASK_UUID)
    return Attempt(
        state_root=state,
        task=task,
        unit=unit,
        key=key,
        run_id="run-1",
        task_id=TASK_UUID,
        fields={"machine_type": "c4-highcpu-16"},
        now=lambda: datetime(2026, 12, 17, tzinfo=UTC),
        sleep=lambda seconds: None,
    )


def test_the_unit_is_the_item_for_a_loop_item_and_the_task_otherwise() -> None:
    assert unit_of("item", "item-2") == "item-2"
    assert unit_of("cpu", "") == "cpu"
    with pytest.raises(ValueError, match="needs an item"):
        unit_of("item", "")
    with pytest.raises(ValueError, match="only the task item"):
        unit_of("cpu", "item-1")
    with pytest.raises(ValueError, match="no task"):
        unit_of("train", "")


def test_the_key_comes_from_the_task_id_and_fits_job_once() -> None:
    key, resolved = attempt_key("item-2", TASK_UUID)
    assert (key, resolved) == (f"item-2-{TASK_UUID}", True)
    assert JOB_KEY_PATTERN.fullmatch(key)
    # Vertex AI resolves the placeholder to the task's id, a signed 64-bit integer (the trial's
    # runs of 2026-12-17): both signs give a key of their own, and both are resolved.
    key, resolved = attempt_key("cpu", "4638065449861382144")
    assert (key, resolved) == ("cpu-4638065449861382144", True)
    assert JOB_KEY_PATTERN.fullmatch(key)
    key, resolved = attempt_key("items", "-2279463577779699712")
    assert (key, resolved) == ("items-n2279463577779699712", True)
    assert JOB_KEY_PATTERN.fullmatch(key)
    assert attempt_key("cpu", "-1")[0] != attempt_key("cpu", "1")[0]
    # The same id gives the same key: a container started again finds its first start.
    assert attempt_key("items", "-2279463577779699712") == (key, True)
    # A placeholder the orchestrator left unresolved still gives a valid key, marked as such.
    key, resolved = attempt_key("cpu", "{{$.pipeline_task_uuid}}")
    assert resolved is False
    assert key.startswith("cpu-unresolved-")
    assert JOB_KEY_PATTERN.fullmatch(key)


def test_every_task_runs_through_the_dispatch(tmp_path: Path) -> None:
    items = run_task(attempt(tmp_path, "items"), SETTINGS, fail=False)
    assert items.output == list(SETTINGS.loop_items)
    for item in SETTINGS.loop_items:
        assert run_task(attempt(tmp_path, "item", item), SETTINGS, fail=False).status == STATUS_DONE
    assert run_task(attempt(tmp_path, "cpu"), SETTINGS, fail=False).status == STATUS_DONE
    assert run_task(attempt(tmp_path, "decide"), SETTINGS, fail=False).output == "b"
    with pytest.raises(FailureOnPurpose):
        run_task(attempt(tmp_path, "fail"), SETTINGS, fail=True)
    run_task(attempt(tmp_path, "after-failure"), SETTINGS, fail=False)
    found = read_json(marker_file(tmp_path, "after-failure"))
    # items and decide only read: after-failure looks at the units that write a marker.
    assert found["units_with_marker"] == ["cpu", *SETTINGS.loop_items]
    assert found["units_without_marker"] == ["gpu", "branch-a", "branch-b", "fail"]
    assert run_task(attempt(tmp_path, "branch-a"), SETTINGS, fail=False).status == STATUS_DONE
    assert has_marker(tmp_path, "branch-a")


def test_the_output_is_a_json_list_or_plain_text(tmp_path: Path) -> None:
    write_output(tmp_path / "out" / "items", Outcome("read", output=["item-1"]))
    assert json.loads((tmp_path / "out" / "items").read_text(encoding="utf-8")) == ["item-1"]
    write_output(tmp_path / "choice", Outcome("read", output="a"))
    assert (tmp_path / "choice").read_text(encoding="utf-8") == "a"
    with pytest.raises(ValueError, match="no output"):
        write_output(tmp_path / "none", Outcome("done"))


def test_the_log_lines_are_one_json_object_each(tmp_path: Path) -> None:
    line = outcome_line(
        attempt(tmp_path, "items"), Outcome("read", output=["item-1", "item-2"]), True
    )
    record = json.loads(line)
    assert record["severity"] == "INFO"
    assert record["trial_output"] == "item-1,item-2"
    assert record["task_id_resolved"] is True
    assert record["machine_type"] == "c4-highcpu-16"
    error = json.loads(failure_line(attempt(tmp_path, "fail"), FailureOnPurpose("on purpose")))
    assert error["severity"] == "ERROR"
    assert error["trial_status"] == "failed"
    assert "\n" not in line


def test_the_process_fields_name_the_machine_the_image_and_the_commit() -> None:
    runtime = V2Runtime(
        machine_type="c4-highcpu-16",
        machine_vcpus=16,
        machine_memory_gb=32.0,
        logical_cpus=16,
        usable_cpus=16,
        cpu_quota=13.0,
        memory_total_gb=31.0,
        thread_setting="all",
        num_threads=13,
        thread_source="cgroup v2 cpu.max",
        memory_limit_gb=24.0,
        image_digest="sha256:" + "1" * 64,
    )
    fields = process_fields(runtime, "abc123", "v2-s6-m0", {})
    assert fields["num_threads"] == "13"
    assert fields["image_digest"] == "sha256:" + "1" * 64
    assert fields["git_commit"] == "abc123"
    assert fields["custom_job_id"] == NOT_SET
    assert (
        process_fields(runtime, "abc123", "v2-s6-m0", {"CLOUD_ML_JOB_ID": "42"})["custom_job_id"]
        == "42"
    )
