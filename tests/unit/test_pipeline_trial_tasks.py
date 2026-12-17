"""The trial's tasks (docs/mlops_v2.md §17.1; v2-s6-m0).

A fixed clock and a sleep that only records its argument make every record computable by hand.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from hmrec.pipeline_trial.state import (
    attempt_file,
    commit_marker,
    failed_records,
    has_marker,
    marker_file,
    read_json,
)
from hmrec.pipeline_trial.tasks import (
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_READ,
    STATUS_SKIPPED,
    Attempt,
    FailureOnPurpose,
    after_failure_task,
    decide_task,
    fail_task,
    items_task,
    marker_task,
)

ITEMS = ("item-1", "item-2", "item-3", "item-4")
NOW = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC)


def attempt(
    state: Path, task: str, unit: str, key: str, slept: list[float] | None = None
) -> Attempt:
    waits = [] if slept is None else slept
    return Attempt(
        state_root=state,
        task=task,
        unit=unit,
        key=key,
        run_id="run-1",
        task_id="task-1",
        fields={"machine_type": "c4-highcpu-16"},
        now=lambda: NOW,
        sleep=waits.append,
    )


def test_a_marker_task_runs_once_and_is_skipped_afterwards(tmp_path: Path) -> None:
    first = marker_task(attempt(tmp_path, "cpu", "cpu", "cpu-a"))
    assert first.status == STATUS_DONE
    marker = read_json(marker_file(tmp_path, "cpu"))
    assert marker["status"] == STATUS_DONE
    assert marker["machine_type"] == "c4-highcpu-16"
    assert marker["at_utc"] == "2026-12-17T12:00:00+00:00"
    second = marker_task(attempt(tmp_path, "cpu", "cpu", "cpu-b"))
    assert second.status == STATUS_SKIPPED
    # The skipped attempt has its own record; the marker is the first attempt's.
    assert read_json(attempt_file(tmp_path, "cpu", "cpu-b"))["status"] == STATUS_SKIPPED
    assert read_json(marker_file(tmp_path, "cpu"))["attempt"] == "cpu-a"


def test_a_loop_item_holds_its_slot_before_its_marker(tmp_path: Path) -> None:
    slept: list[float] = []
    marker_task(attempt(tmp_path, "item", "item-1", "item-1-a", slept), hold_seconds=90)
    assert slept == [90]
    assert has_marker(tmp_path, "item-1")
    # A finished item does not hold its slot again.
    marker_task(attempt(tmp_path, "item", "item-1", "item-1-b", slept), hold_seconds=90)
    assert slept == [90]


def test_items_lists_the_items_without_a_marker_and_an_empty_list_when_all_are_done(
    tmp_path: Path,
) -> None:
    assert items_task(attempt(tmp_path, "items", "items", "i-a"), ITEMS).output == list(ITEMS)
    commit_marker(tmp_path, "item-3", "x", {"status": "done"})
    outcome = items_task(attempt(tmp_path, "items", "items", "i-b"), ITEMS)
    assert outcome.status == STATUS_READ
    assert outcome.output == ["item-1", "item-2", "item-4"]
    for item in ("item-1", "item-2", "item-4"):
        commit_marker(tmp_path, item, "x", {"status": "done"})
    assert items_task(attempt(tmp_path, "items", "items", "i-c"), ITEMS).output == []
    assert read_json(attempt_file(tmp_path, "items", "i-c"))["output"] == []


def test_decide_chooses_a_only_when_the_gpu_task_and_every_item_finished(tmp_path: Path) -> None:
    for item in ITEMS:
        commit_marker(tmp_path, item, "x", {"status": "done"})
    assert decide_task(attempt(tmp_path, "decide", "decide", "d-a"), ITEMS).output == "b"
    commit_marker(tmp_path, "gpu", "x", {"status": "done"})
    assert decide_task(attempt(tmp_path, "decide", "decide", "d-b"), ITEMS).output == "a"


def test_fail_fails_on_purpose_sets_its_record_aside_and_makes_no_marker(tmp_path: Path) -> None:
    with pytest.raises(FailureOnPurpose, match="fails on purpose"):
        fail_task(attempt(tmp_path, "fail", "fail", "fail-a"), fail=True)
    assert not has_marker(tmp_path, "fail")
    assert failed_records(tmp_path) == ["fail-fail-a.json"]
    record = read_json(attempt_file(tmp_path, "fail", "fail-a"))
    assert record["status"] == STATUS_FAILED
    assert record["failed_record"] == "fail-fail-a.json"
    # The rerun with fail=false finishes the unit; the failed record stays.
    assert fail_task(attempt(tmp_path, "fail", "fail", "fail-b"), fail=False).status == STATUS_DONE
    assert has_marker(tmp_path, "fail")
    assert failed_records(tmp_path) == ["fail-fail-a.json"]


def test_after_failure_records_what_it_found(tmp_path: Path) -> None:
    commit_marker(tmp_path, "cpu", "x", {"status": "done"})
    with pytest.raises(FailureOnPurpose):
        fail_task(attempt(tmp_path, "fail", "fail", "fail-a"), fail=True)
    outcome = after_failure_task(
        attempt(tmp_path, "after-failure", "after-failure", "af-a"), ["cpu", "fail"]
    )
    assert outcome.status == STATUS_DONE
    marker = read_json(marker_file(tmp_path, "after-failure"))
    assert marker["units_with_marker"] == ["cpu"]
    assert marker["units_without_marker"] == ["fail"]
    assert marker["failed_records"] == ["fail-fail-a.json"]
