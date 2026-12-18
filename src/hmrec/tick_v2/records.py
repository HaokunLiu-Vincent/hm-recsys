"""The tick's records: write-once JSON, a task's record, a failed try's record, the tables.

docs/mlops_v2.md §6.3: the project's state decides what is finished, not the orchestrator's cache.
A task (or a shard's task, a "unit") is finished iff its record task.json exists; the record is
written LAST and ONCE (mode "x"), after the task's outputs are committed. A task whose record
exists starts, finds it, records "skipped" in the tasks table and ends. A try that raised writes a
record of its own into .failed/, kept and never reused.

A record names files by their key below the bucket ("states/<state>/<path>", the rule of
2026-12-09), never by a mount path. This module imports only the standard library and
hmrec.csv_records.
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hmrec.csv_records import append_row, read_rows
from hmrec.tick_v2.settings import file_sha256

TASKS_TABLE = "tasks.csv"
TASK_COLUMNS = (
    "recorded_at_utc",
    "anchor",
    "attempt",
    "unit",
    "status",
    "run",
    "seconds",
    "detail",
    "git_commit",
)
TICKS_TABLE = "ticks.csv"
TICK_COLUMNS = (
    "recorded_at_utc",
    "run",
    "anchor",
    "week",
    "attempt",
    "kind",
    "decision",
    "work_state",
    "git_commit",
    "pipeline_digest",
    "gpu_digest",
)
DONE, SKIPPED, FAILED = "done", "skipped", "failed"


def utc_now() -> str:
    """The time now, UTC, to the second."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def write_new_json(path: Path, record: Mapping[str, Any]) -> None:
    """Write a record into a NEW file; fail if it exists (records are written once)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(record, indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    """Read one JSON object.

    Raises:
        ValueError: If the file does not hold an object.
    """
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"{path.name} does not hold a JSON object")
    return content


@dataclass(frozen=True)
class FileEntry:
    """One file a record names.

    Attributes:
        key: Its key below the bucket ("states/<state>/<path>").
        sha256: Its sha256.
        size: Its bytes.
    """

    key: str
    sha256: str
    size: int

    def plain(self) -> dict[str, Any]:
        """The entry as JSON fields."""
        return {"key": self.key, "sha256": self.sha256, "bytes": self.size}


def bucket_key(path: Path, bucket_root: Path) -> str:
    """A file's key below the bucket (the mount's root is not written).

    Raises:
        ValueError: If the file is not below the bucket's root.
    """
    return path.relative_to(bucket_root).as_posix()


def folder_entries(folder: Path, bucket_root: Path) -> list[FileEntry]:
    """Every file of a committed folder (and its record <folder>.json), with its sha256."""
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    record = folder.with_name(f"{folder.name}.json")
    if record.exists():
        files.append(record)
    return [
        FileEntry(bucket_key(path, bucket_root), file_sha256(path), path.stat().st_size)
        for path in files
    ]


def entries_bytes(entries: Iterable[FileEntry]) -> int:
    """The bytes of the files a record names."""
    return sum(entry.size for entry in entries)


def append_task_row(results: Path, row: Mapping[str, str]) -> None:
    """One row of {pipeline state}/results/tasks.csv (a task's outcome in one run)."""
    append_row(results / TASKS_TABLE, TASK_COLUMNS, {"recorded_at_utc": utc_now(), **row})


def append_tick_row(results: Path, row: Mapping[str, str]) -> None:
    """One row of {pipeline state}/results/ticks.csv (guard's decision in one run)."""
    append_row(results / TICKS_TABLE, TICK_COLUMNS, {"recorded_at_utc": utc_now(), **row})


def tick_rows(results: Path) -> list[dict[str, str]]:
    """The rows of ticks.csv ([] before the first)."""
    return read_rows(results / TICKS_TABLE, TICK_COLUMNS)
