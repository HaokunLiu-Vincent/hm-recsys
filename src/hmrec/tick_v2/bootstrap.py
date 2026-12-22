"""The bootstrap state: frozen files copied once, each checked by sha256 (docs/mlops_v2.md §6.2).

The first tick of a pipeline state starts from the state at the end of T3, as stage 5 m0 left it.
Each entry of configs/v2/tick.yaml (bootstrap) is a committed output of a frozen state:

    a folder   <folder>/ holding files only, and its record <folder>.json beside it, whose
               "files" maps each file's name to its sha256 (hmrec.r6_search.records)
    a file     <file> and its record <stem>.json beside it, whose "sha256" is the file's
               (hmrec.recall_diagnosis.records, a step's file such as recall/T4/queries.parquet)

Each is copied into the bootstrap state (<pipeline>-boot) at the same place, so the functions of
stages 2-5 read it there as they read it in its frozen state. The source is checked against its
record BEFORE the copy; each file is written through a staging name and renamed, never replacing
a file; the record is copied LAST; the copy is checked against the record again. The frozen states
are read, never written. The bootstrap's own record, bootstrap.json, is written last of all: the
bootstrap is complete iff it exists. A copy that stopped is finished by a rerun (a file already
in place with the record's sha256 is kept).

This module imports only the standard library and the tick's plain modules.
"""

import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.logging_utils import get_logger
from hmrec.tick_v2.records import FileEntry, bucket_key, read_json, utc_now, write_new_json
from hmrec.tick_v2.settings import FrozenEntry, file_sha256

LOGGER = get_logger(__name__)
BOOTSTRAP_RECORD = "bootstrap.json"
STAGING_SUFFIX = ".partial"


@dataclass(frozen=True)
class CopyPlan:
    """One file to copy.

    Attributes:
        source: The frozen file.
        target: Its place in the bootstrap state.
        sha256: What its record says.
    """

    source: Path
    target: Path
    sha256: str


def record_of(path: Path, is_file: bool) -> Path:
    """The record beside a step's file (<stem>.json) or a committed folder (<name>.json).

    A folder's name may hold a dot ("r6_twotower.v2"), so only a file loses its suffix.
    """
    return path.with_name(f"{path.stem if is_file else path.name}.json")


def entry_plans(entry: FrozenEntry, source_root: Path, target_root: Path) -> list[CopyPlan]:
    """The files of one entry with their recorded sha256, the record itself last.

    Raises:
        ValueError: If the source's files differ from its record (before anything is copied).
    """
    source = source_root / entry.path
    record_file = record_of(source, entry.is_file)
    record = read_json(record_file)
    if entry.is_file:
        expected = {source.name: str(record["sha256"])}
        files = {source.name: source}
    else:
        expected = {str(name): str(sha) for name, sha in record["files"].items()}
        files = {path.name: path for path in source.iterdir() if path.is_file()}
        if set(files) != set(expected):
            raise ValueError(f"{entry.state}/{entry.path}: its files are not its record's")
    target = target_root / entry.path
    plans = []
    for name in sorted(expected):
        destination = target if entry.is_file else target / name
        plans.append(CopyPlan(files[name], destination, expected[name]))
    plans.append(CopyPlan(record_file, record_of(target, entry.is_file), file_sha256(record_file)))
    return plans


def copy_checked(plan: CopyPlan) -> None:
    """Copy one file through a staging name, checked before and after; keep a finished copy.

    Raises:
        ValueError: If the source or the copy is not the recorded file, or a different file is
            already in the target's place.
    """
    if plan.target.exists():
        if file_sha256(plan.target) != plan.sha256:
            raise ValueError(
                f"{plan.target.name} is in place with another sha256; nothing is replaced"
            )
        return
    if file_sha256(plan.source) != plan.sha256:
        raise ValueError(f"{plan.source.name}: the frozen file is not its record's")
    staging = plan.target.with_name(plan.target.name + STAGING_SUFFIX)
    plan.target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(plan.source, staging)
    if file_sha256(staging) != plan.sha256:
        raise ValueError(f"{plan.target.name}: the copy differs from the frozen file")
    staging.rename(plan.target)


def copy_entries(
    entries: Sequence[FrozenEntry], bucket_root: Path, target_root: Path
) -> list[FileEntry]:
    """Copy every entry into the bootstrap state; the copied files, as the record names them."""
    copied = []
    for entry in entries:
        start = time.perf_counter()
        plans = entry_plans(entry, bucket_root / entry.state, target_root)
        files = []
        for plan in plans:
            copy_checked(plan)
            files.append(
                FileEntry(
                    bucket_key(plan.target, bucket_root), plan.sha256, plan.target.stat().st_size
                )
            )
        copied += files
        LOGGER.info("bootstrap: %s/%s: %d files, %.3f GB, %.1f s", entry.state, entry.path,
                    len(files), sum(file.size for file in files) / 1e9,
                    time.perf_counter() - start)  # fmt: skip
    return copied


def build_bootstrap(
    entries: Sequence[FrozenEntry],
    bucket_root: Path,
    target_root: Path,
    fields: Mapping[str, Any],
) -> dict[str, Any]:
    """The bootstrap state, copied and recorded (see the module docstring); its record.

    Args:
        entries: The bootstrap's entries (its folders, then a buyers-mode state's rehearsal
            inputs).
        bucket_root: The bucket's mount (the folder above states/).
        target_root: The bootstrap state's root.
        fields: What the record says besides the files (the run, the commit, the config).

    Raises:
        FileExistsError: If the bootstrap is complete already (it is written once).
    """
    record_file = target_root / BOOTSTRAP_RECORD
    if record_file.exists():
        raise FileExistsError(
            f"{bucket_key(record_file, bucket_root)} exists: the bootstrap is written once"
        )
    copied = copy_entries(entries, bucket_root, target_root)
    record = {
        **fields,
        "sources": [f"{entry.state}/{entry.path}" for entry in entries],
        "files": [entry.plain() for entry in copied],
        "bytes": sum(entry.size for entry in copied),
        "written_at_utc": utc_now(),
    }
    write_new_json(record_file, record)
    return record


def bootstrap_complete(target_root: Path) -> bool:
    """True if the bootstrap's record exists."""
    return (target_root / BOOTSTRAP_RECORD).exists()


def check_bootstrap(target_root: Path, bucket_root: Path) -> list[str]:
    """The bootstrap's files whose sha256 differs from its record (an empty list: all equal).

    Raises:
        FileNotFoundError: If the bootstrap is not complete.
    """
    record = read_json(target_root / BOOTSTRAP_RECORD)
    differing = []
    for entry in record["files"]:
        path = bucket_root / str(entry["key"])
        if not path.exists() or file_sha256(path) != str(entry["sha256"]):
            differing.append(str(entry["key"]))
    return differing
