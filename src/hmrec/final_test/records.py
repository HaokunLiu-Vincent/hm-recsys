"""The tables of v2-s5-m0 (docs/proposal.md §5.14), all in {m0's state}/results/.

    final_test_parts_{part}       one row once the part has finished and its checks passed
    final_test_files_{part}       every committed file of the part: its folder (relative to the
                                  state), name, sha256 and bytes
    final_test_checks_{part}      every check of the part: week, check, passed, detail
    final_test_timing_{part}      the seconds and the true peak of each step of the part
    frozen_predictions            the Top-12 files of T1-T4 for each order, written once by
                                  predictions-T: the manifest the gate checks in m1
    t_table                       the label-free table of the T weeks (part t-table)

BLIND RECORDS (configs/v2/final_test.yaml, blind_t_records): a row about a T week, or about a
training whose window holds a T week, carries no count of labelled rows (positives, sample rows,
training rows or batches) and no training loss; a file is recorded by its bytes and sha256 only.
blind_fields raises if a row about such a week carries a forbidden field.

This module imports neither polars, torch nor lightgbm.
"""

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from hmrec.ranking.records import write_once

PARTS = "final_test_parts"
FILES = "final_test_files"
CHECKS = "final_test_checks"
TIMING = "final_test_timing"
FROZEN = "frozen_predictions"
T_TABLE = "t_table"
PART_COLUMNS = (
    "part", "weeks", "machine_type", "device", "num_threads", "image_digest", "git_commit",
    "run_id", "finished_at_utc",
)  # fmt: skip
FILE_COLUMNS = ("part", "kind", "week", "folder", "file", "sha256", "bytes")
CHECK_COLUMNS = ("part", "week", "check", "passed", "detail")
TIMING_COLUMNS = (
    "part", "week", "step", "seconds", "process_max_rss_gb", "machine_type", "num_threads",
    "git_commit",
)  # fmt: skip
FROZEN_COLUMNS = ("week", "order", "folder", "file", "sha256", "bytes", "queries")
# The fields that a blind row may not carry (they count labelled rows or fit labels).
FORBIDDEN_IN_BLIND = (
    "rows", "positives", "labels", "hits", "train_rows", "train_queries", "batches", "loss",
    "mean_loss", "losses", "recall", "recall_sum", "map", "ap_sum",
)  # fmt: skip


def table_file(results: Path, table: str, part: str) -> Path:
    """{results}/{table}_{part}.csv."""
    return results / f"{table}_{part}.csv"


def finished_parts(results: Path) -> set[str]:
    """The parts whose parts row exists."""
    prefix = f"{PARTS}_"
    return {path.stem[len(prefix) :] for path in results.glob(f"{prefix}*.csv")}


def now_utc() -> str:
    """The UTC time to the second, ISO format."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def file_sha256(path: Path) -> str:
    """The sha256 of a file's bytes, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def folder_rows(part: str, kind: str, week: str, folder: Path, state_root: Path) -> list[
    dict[str, str]
]:  # fmt: skip
    """One FILES row per file of a committed folder (its record included), sorted by name.

    The folder is named by its place in the state (AGENTS.md §13: no mount path).
    """
    relative = str(folder.relative_to(state_root))
    return [
        {"part": part, "kind": kind, "week": week, "folder": relative, "file": path.name,
         "sha256": file_sha256(path), "bytes": str(path.stat().st_size)}
        for path in sorted(folder.iterdir()) if path.is_file()
    ]  # fmt: skip


def blind_fields(row: Mapping[str, object], blind: bool) -> Mapping[str, object]:
    """The row as it is, after checking that a blind row carries no forbidden field.

    Raises:
        ValueError: If `blind` and the row holds one of FORBIDDEN_IN_BLIND.
    """
    if blind:
        found = [name for name in row if name in FORBIDDEN_IN_BLIND]
        if found:
            raise ValueError(f"a blind record may not carry {found}")
    return row


def check_row(part: str, week: str, check: str, detail: str) -> dict[str, str]:
    """One CHECKS row of a passed check (a failed check raises before it is written)."""
    return {"part": part, "week": week, "check": check, "passed": "True", "detail": detail}


def write_rows(results: Path, table: str, part: str, columns: Sequence[str],
               rows: Iterable[Mapping[str, str]]) -> None:  # fmt: skip
    """Write the part's table once (or find it with exactly these rows)."""
    write_once(table_file(results, table, part), columns, list(rows))
