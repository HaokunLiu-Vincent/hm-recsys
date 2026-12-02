"""The step records and files of the recall diagnosis that both parts read (v2-s1-m1).

Shared by the generation (part B, torch side) and the evaluation (part C, which loads
neither torch nor lightgbm), so this module imports neither.

    {state}/recall/{fold}/{step}.json   a step's record, written LAST; an output is
                                        complete only with its record
"""

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from hmrec.locks import ALL_CHANNELS, check_file_sha256
from hmrec.paths import RecallDiagnosisPaths

QUERIES_STEP = "queries"
STEPS = (QUERIES_STEP, *ALL_CHANNELS)
GENERATION_TABLE = "recall_generation"
LABEL_ACCESS_TABLE = "label_access"


def read_record(path: Path) -> dict[str, Any]:
    """A step's record (a JSON object)."""
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"{path}: a record is a JSON object")
    return content


def step_output_file(paths: RecallDiagnosisPaths, fold: str, step: str) -> Path:
    """The file a step writes: the query list or a channel's candidates."""
    if step == QUERIES_STEP:
        return paths.diagnosis_queries_file(fold)
    if step not in ALL_CHANNELS:
        raise ValueError(f"unknown step {step!r}; expected one of {STEPS}")
    return paths.diagnosis_candidates_file(fold, step)


def step_is_done(paths: RecallDiagnosisPaths, fold: str, step: str) -> bool:
    """True if the step's record exists.

    Raises:
        FileExistsError: If the step's output exists without its record: a
            half-finished step. A person looks at it first; nothing is removed.
    """
    if paths.diagnosis_record_file(fold, step).is_file():
        return True
    output = step_output_file(paths, fold, step)
    if output.exists():
        raise FileExistsError(f"{output} exists without its record: a half-finished step")
    return False


def verified_step_file(paths: RecallDiagnosisPaths, fold: str, step: str) -> Path:
    """A finished step's file, after its sha256 was compared with its record.

    Raises:
        FileNotFoundError: If the step has not finished (no record).
        ValueError: If the file is not the recorded one.
    """
    record_file = paths.diagnosis_record_file(fold, step)
    if not record_file.is_file():
        raise FileNotFoundError(
            f"{record_file} is missing: the step {fold} {step} has not finished"
        )
    output = step_output_file(paths, fold, step)
    check_file_sha256(output, str(read_record(record_file)["sha256"]))
    return output


def read_week_queries(paths: RecallDiagnosisPaths, fold: str) -> pl.DataFrame:
    """The query list of a D week (one row per query), checked against its record."""
    return pl.read_parquet(verified_step_file(paths, fold, QUERIES_STEP))


def move_into_place(staged: Path, target: Path) -> None:
    """Move one written file to its place; an existing file is never replaced.

    A single file is moved, never a folder: a mounted bucket cannot rename a folder
    (docs/proposal.md §7.2).
    """
    if target.exists():
        raise FileExistsError(f"{target} exists; an output is never replaced")
    target.parent.mkdir(parents=True, exist_ok=True)
    staged.rename(target)


def write_new_table(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
    """Write a whole table once; an existing table is never replaced.

    Raises:
        FileExistsError: If the file exists.
        ValueError: If a row has other columns than `columns`.
    """
    if path.exists():
        raise FileExistsError(f"{path} exists; a table of the diagnosis is written once")
    for row in rows:
        if list(row) != list(columns):
            raise ValueError(f"row has columns {list(row)}, expected {list(columns)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)
