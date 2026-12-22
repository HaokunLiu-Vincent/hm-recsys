"""The tick's records: write-once JSON, a task's record, a failed try's record, the tables.

docs/mlops_v2.md §6.3: the project's state decides what is finished, not the orchestrator's cache.
A task (or a shard's task, a "unit") is finished iff its record task.json exists; the record is
written LAST and ONCE (mode "x"), after the task's outputs are committed. A task whose record
exists starts, finds it, records "skipped" in the tasks table and ends. A try that raised writes a
record of its own into .failed/, kept and never reused. A try that was killed can write nothing: the
next run's guard finds its start record without an end and records it (hmrec.tick_v2.tries).

A record names files by their key below the bucket ("states/<state>/<path>", the rule of
2026-12-09), never by a mount path. This module imports only the standard library and
hmrec.csv_records.
"""

import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hmrec.csv_records import append_row, read_rows
from hmrec.tick_v2.settings import file_sha256

TASKS_TABLE = "tasks.csv"  # attempts 1 and 2 of the T4 tick of v2-s6-m1 only (see TASK_ROWS_DIR)
# One file per try of a unit, never appended by another task: tasks that run side by side on
# different machines appended to one tasks.csv through the bucket's mount, and the mount
# rewrites a whole object on each append, so one task's append failed with "Stale file handle"
# (v2-s6-m1, attempt 2 of the T4 tick; two appends at once can also lose a row).
TASK_ROWS_DIR = "tasks"
TASK_COLUMNS: tuple[str, ...] = (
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
DONE, SKIPPED, FAILED, KILLED = "done", "skipped", "failed", "killed"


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


def task_row_file(results: Path, row: Mapping[str, str], try_key: str) -> Path:
    """{pipeline state}/results/tasks/<anchor>-a<n>.<try key>.<status>.csv: one try's row."""
    name = f"{row['anchor']}-a{row['attempt']}.{try_key}.{row['status']}.csv"
    return results / TASK_ROWS_DIR / name


def write_task_row(results: Path, row: Mapping[str, str], try_key: str) -> Path:
    """A unit's outcome in one try, as a file of its own, written once; its path.

    Raises:
        FileExistsError: If the try's file of that status exists.
    """
    path = task_row_file(results, row, try_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(TASK_COLUMNS))
        writer.writeheader()
        writer.writerow({"recorded_at_utc": utc_now(), **row})
    return path


def task_rows(results: Path) -> list[dict[str, str]]:
    """Every try's row (results/tasks/), in the order they were recorded."""
    rows = [row for path in sorted((results / TASK_ROWS_DIR).glob("*.csv"))
            for row in read_rows(path, TASK_COLUMNS)]  # fmt: skip
    return sorted(rows, key=lambda row: row["recorded_at_utc"])


def append_tick_row(results: Path, row: Mapping[str, str]) -> None:
    """One row of {pipeline state}/results/ticks.csv (guard's decision in one run)."""
    append_row(results / TICKS_TABLE, TICK_COLUMNS, {"recorded_at_utc": utc_now(), **row})


def tick_rows(results: Path) -> list[dict[str, str]]:
    """The rows of ticks.csv ([] before the first)."""
    return read_rows(results / TICKS_TABLE, TICK_COLUMNS)
