"""The records of the recall search: complete outputs, sha256-checked reads (v2-s2-m0).

An output of one week is complete only when its record {state}/search/{fold}/{name}.json
exists; the record is written last and is never replaced. A file without a record is a
half-finished step: the run stops, and nothing is deleted. A reader takes a file only
after checking its sha256 against the record.

This module imports neither polars, torch nor lightgbm.
"""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hmrec.locks import file_sha256
from hmrec.paths import RecallDiagnosisPaths
from hmrec.recall_search.settings import R6_VECTORS_STEP
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

GENERATION_TABLE = "search_generation"
CONFIGURATION_TABLE = "search_configurations"
SELECTION_TABLE = "search_selection"
DEPTH_TABLE = "search_depth"
OVERLAP_TABLE = "search_overlap"
PREFIX_TABLE = "search_prefix_check"
RUNS_TABLE = "search_runs"
KEPT_TABLE = "search_kept"
# One row per generation step of a week (search_generation_{fold}.csv).
GENERATION_COLUMNS = (
    "run_id",
    "fold",
    "step",
    "channel",
    "cutoff",
    "rows",
    "queries_with_rows",
    "seconds",
    "process_max_rss_gb",
    "detail",
    *RUNTIME_COLUMNS,
    *DEVICE_COLUMNS,
    "git_commit",
    "finished_at_utc",
)


def read_json(path: Path) -> dict[str, Any]:
    """A record as a dict."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_record(path: Path, record: Mapping[str, Any]) -> None:
    """Write a record that does not exist yet (last, after the output is in place).

    Raises:
        FileExistsError: If the record exists: a record is never replaced.
    """
    if path.exists():
        raise FileExistsError(f"{path} exists; a record is never replaced")
    path.write_text(json.dumps(dict(record), indent=2) + "\n", encoding="utf-8")


def output_paths(paths: RecallDiagnosisPaths, fold: str, step: str) -> list[Path]:
    """The output a step writes: one parquet file, or the R6 vectors folder."""
    if step == R6_VECTORS_STEP:
        return [paths.search_vectors_dir(fold)]
    return [paths.search_output_file(fold, step)]


def step_is_done(paths: RecallDiagnosisPaths, fold: str, step: str) -> bool:
    """True if the step's record exists.

    Raises:
        FileExistsError: If an output exists without its record (a half-finished step).
    """
    if paths.search_record_file(fold, step).exists():
        return True
    for output in output_paths(paths, fold, step):
        if output.exists():
            raise FileExistsError(
                f"{output} exists without its record: a half-finished step; nothing is deleted"
            )
    return False


def verified_output(paths: RecallDiagnosisPaths, fold: str, step: str) -> Path:
    """The step's output after checking every file's sha256 against the record.

    Raises:
        FileNotFoundError: If the record does not exist.
        ValueError: If a file's sha256 differs from the record.
    """
    record = read_json(paths.search_record_file(fold, step))
    output = output_paths(paths, fold, step)[0]
    files = record["files"]
    for name, sha256 in files.items():
        target = output / name if output.is_dir() or step == R6_VECTORS_STEP else output
        if file_sha256(target) != sha256:
            raise ValueError(f"{target}: sha256 differs from its record")
    return output


def file_hashes(output: Path) -> dict[str, str]:
    """sha256 of each file of an output: the file itself, or every file of a folder."""
    if output.is_dir():
        return {child.name: file_sha256(child) for child in sorted(output.iterdir())}
    return {output.name: file_sha256(output)}


def keep_output(
    source: RecallDiagnosisPaths,
    target: RecallDiagnosisPaths,
    fold: str,
    name: str,
    staging: Path,
) -> dict[str, Any]:
    """Copy one output and its record from the scratch state into the kept state.

    The copy is written to `staging` first, its sha256 is checked against the source's
    record, it is moved into place, and the record is written last with "kept_from".
    An output that is already kept is not copied again.

    Returns:
        The record in the kept state.

    Raises:
        ValueError: If the copy's sha256 differs from the source's record.
    """
    if target.search_record_file(fold, name).exists():
        return read_json(target.search_record_file(fold, name))
    record = read_json(source.search_record_file(fold, name))
    source_file = verified_output(source, fold, name)
    staged = staging / source_file.name
    staged.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_file, staged)
    if file_hashes(staged) != record["files"]:
        raise ValueError(f"{name} of {fold}: the copy's sha256 differs from its record")
    target_file = target.search_output_file(fold, name)
    if target_file.exists():
        raise FileExistsError(f"{target_file} exists without its record; nothing is replaced")
    target_file.parent.mkdir(parents=True, exist_ok=True)
    staged.rename(target_file)
    kept = {**record, "kept_from": bucket_key(source, source.search_output_file(fold, name))}
    write_record(target.search_record_file(fold, name), kept)
    return kept


def bucket_key(paths: RecallDiagnosisPaths, path: Path) -> str:
    """A path of a state as its key below the bucket, e.g. "scratch/s2m0-search/search/D1/x".

    Never the mounted path: that holds the bucket's name, which no record of the
    repository may hold (AGENTS.md §12).
    """
    bucket_root = paths.state_root.parent.parent
    return path.relative_to(bucket_root).as_posix()
