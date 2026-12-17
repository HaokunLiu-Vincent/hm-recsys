"""The trial's state: markers, attempt records, staging and failed files (v2-s6-m0).

docs/mlops_v2.md §17 and §6.3: a pipeline run's tasks find what is finished in the PROJECT's
state, not in the orchestrator's cache (caching is off). The trial shows this with markers:

    {state}/trial/markers/{unit}.json             written once, last, when a unit finished
    {state}/trial/attempts/{unit}/{attempt}.json  one record per attempt (done, skipped, failed)
    {state}/trial/.staging/{unit}-{attempt}.json  a unit's record before it is committed
    {state}/trial/.failed/{unit}-{attempt}.json   the staging record of an attempt that failed

A unit is a task, or one loop item ("item-1"). A marker is written through its staging file
and a rename, so a marker that exists is complete. Nothing here deletes a file: a staging
file is renamed to the marker or to `.failed/`. On a mounted bucket a rename is a copy and a
delete of that one object, which the runtime account of v2 jobs may do.

Every function takes the state root and returns or writes small JSON records; nothing is
computed of the system. This module imports only the standard library.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

TRIAL_DIR = "trial"
MARKERS_DIR = "markers"
ATTEMPTS_DIR = "attempts"
STAGING_DIR = ".staging"
FAILED_DIR = ".failed"

Record = Mapping[str, str | int | bool | list[str]]


def trial_dir(state_root: Path) -> Path:
    """{state}/trial/: everything the trial's tasks write, except the job records."""
    return state_root / TRIAL_DIR


def marker_file(state_root: Path, unit: str) -> Path:
    """The marker of a finished unit."""
    return trial_dir(state_root) / MARKERS_DIR / f"{unit}.json"


def attempt_file(state_root: Path, unit: str, attempt: str) -> Path:
    """The record of one attempt of a unit."""
    return trial_dir(state_root) / ATTEMPTS_DIR / unit / f"{attempt}.json"


def staging_file(state_root: Path, unit: str, attempt: str) -> Path:
    """Where an attempt writes the unit's record before it is committed."""
    return trial_dir(state_root) / STAGING_DIR / f"{unit}-{attempt}.json"


def failed_file(state_root: Path, unit: str, attempt: str) -> Path:
    """Where the staging record of a failed attempt is moved."""
    return trial_dir(state_root) / FAILED_DIR / f"{unit}-{attempt}.json"


def write_new_json(path: Path, record: Record) -> None:
    """Write a record into a NEW file; fail if the file exists (records are written once)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Mode "x": an existing record is never replaced.
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(record, indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> dict[str, object]:
    """Read one record."""
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return content


def has_marker(state_root: Path, unit: str) -> bool:
    """True if the unit finished in an earlier attempt."""
    return marker_file(state_root, unit).exists()


def commit_marker(state_root: Path, unit: str, attempt: str, record: Record) -> Path:
    """Write the unit's record to staging, then rename it to the marker; return the marker.

    Raises:
        FileExistsError: If the unit already has a marker (a marker is written once).
    """
    marker = marker_file(state_root, unit)
    if marker.exists():
        raise FileExistsError(f"{unit} already has a marker: {marker.name}; it is written once")
    staging = staging_file(state_root, unit, attempt)
    write_new_json(staging, record)
    marker.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(marker)
    return marker


def set_aside_failed(state_root: Path, unit: str, attempt: str, record: Record) -> Path:
    """Write the unit's record to staging, then move it to `.failed/`; return its new path.

    This is what a step of the pipeline does when its work raised: the staging output is
    kept for the diagnosis and never becomes the unit's marker (docs/mlops_v2.md §6.1).
    """
    staging = staging_file(state_root, unit, attempt)
    write_new_json(staging, record)
    target = failed_file(state_root, unit, attempt)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(target)
    return target


def write_attempt(state_root: Path, unit: str, attempt: str, record: Record) -> Path:
    """Write the record of one attempt; return its path."""
    path = attempt_file(state_root, unit, attempt)
    write_new_json(path, record)
    return path


def pending_units(state_root: Path, units: Sequence[str]) -> list[str]:
    """The units without a marker, in the given order (a loop's items of this run)."""
    return [unit for unit in units if not has_marker(state_root, unit)]


def failed_records(state_root: Path) -> list[str]:
    """The names of the files in `.failed/`, sorted (what after-failure reports)."""
    folder = trial_dir(state_root) / FAILED_DIR
    if not folder.exists():
        return []
    return sorted(path.name for path in folder.iterdir() if path.is_file())
