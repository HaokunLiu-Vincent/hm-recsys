"""The trial's state: markers, attempts, staging and failed records (v2-s6-m0)."""

import json
from pathlib import Path

import pytest

from hmrec.pipeline_trial.state import (
    attempt_file,
    commit_marker,
    failed_file,
    failed_records,
    has_marker,
    marker_file,
    pending_units,
    read_json,
    set_aside_failed,
    staging_file,
    write_attempt,
    write_new_json,
)


def test_a_marker_is_committed_through_its_staging_file_and_written_once(tmp_path: Path) -> None:
    marker = commit_marker(tmp_path, "cpu", "cpu-run1", {"status": "done"})
    assert marker == marker_file(tmp_path, "cpu")
    assert read_json(marker) == {"status": "done"}
    # The staging file was renamed to the marker: nothing stays in .staging/.
    assert not staging_file(tmp_path, "cpu", "cpu-run1").exists()
    assert has_marker(tmp_path, "cpu")
    with pytest.raises(FileExistsError, match="written once"):
        commit_marker(tmp_path, "cpu", "cpu-run2", {"status": "done"})
    assert read_json(marker) == {"status": "done"}


def test_a_failed_attempt_is_set_aside_and_makes_no_marker(tmp_path: Path) -> None:
    moved = set_aside_failed(tmp_path, "fail", "fail-run1", {"status": "failed"})
    assert moved == failed_file(tmp_path, "fail", "fail-run1")
    assert read_json(moved) == {"status": "failed"}
    assert not has_marker(tmp_path, "fail")
    assert not staging_file(tmp_path, "fail", "fail-run1").exists()
    assert failed_records(tmp_path) == ["fail-fail-run1.json"]


def test_failed_records_of_a_state_without_failures_is_empty(tmp_path: Path) -> None:
    assert failed_records(tmp_path) == []


def test_pending_units_keeps_the_order_of_the_units_without_a_marker(tmp_path: Path) -> None:
    commit_marker(tmp_path, "item-2", "a", {"status": "done"})
    assert pending_units(tmp_path, ["item-1", "item-2", "item-3"]) == ["item-1", "item-3"]
    for unit in ("item-1", "item-3"):
        commit_marker(tmp_path, unit, "b", {"status": "done"})
    assert pending_units(tmp_path, ["item-1", "item-2", "item-3"]) == []


def test_an_attempt_record_is_written_once(tmp_path: Path) -> None:
    path = write_attempt(tmp_path, "item-1", "item-1-run1", {"status": "skipped"})
    assert path == attempt_file(tmp_path, "item-1", "item-1-run1")
    assert json.loads(path.read_text(encoding="utf-8")) == {"status": "skipped"}
    with pytest.raises(FileExistsError):
        write_attempt(tmp_path, "item-1", "item-1-run1", {"status": "done"})


def test_a_record_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_json(path)
    with pytest.raises(FileExistsError):
        write_new_json(path, {"a": "b"})
