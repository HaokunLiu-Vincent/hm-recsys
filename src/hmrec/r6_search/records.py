"""The outputs, records and tables of the search of R6 (v2-s2-m1; docs/proposal.md §5.4).

Every output is a folder below {state}/r6_search/ (hmrec.paths.RecallDiagnosisPaths.r6_*):
a set of training arrays, the checkpoints of one training, the vectors of one week, the
models of one update chain. An output is complete only when its record {folder}.json
exists. The files are written into a staging folder of the run, moved into place one by
one (a mounted bucket renames files, not folders), and the record, with the sha256 of
every file, is written LAST; it is never replaced. A folder without its record is a
half-finished output: the run stops and nothing is deleted. A reader takes a folder only
after checking every file against the record.

Tables go to {state}/results/. A table of one part (a training, a week, an update chain)
is written by that part's job alone, so jobs of different parts may run side by side on
the state (docs/proposal.md §7.7).

This module imports neither polars, torch nor lightgbm.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hmrec.paths import RecallDiagnosisPaths
from hmrec.recall_diagnosis.records import move_into_place
from hmrec.recall_search.records import file_hashes, read_json, write_record
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

ARRAYS_TABLE = "r6_arrays"
TRAINING_TABLE = "r6_training"  # r6_training_{option}
VECTORS_TABLE = "r6_vectors"  # r6_vectors_{option}
UPDATE_TABLE = "r6_update"  # r6_update_{option}
MEASURE_TABLE = "r6_measures"  # r6_measures_{fold}
LABEL_ACCESS_TABLE = "label_access"  # label_access_{part}

ARRAYS_COLUMNS = (
    "run_id", "key", "window_days", "history_length", "n_samples", "n_groups", "n_users",
    "n_articles", "mean_history_length", "empty_history_share", "array_bytes", "matches_v1",
    "seconds", "process_max_rss_gb", *RUNTIME_COLUMNS, *DEVICE_COLUMNS, "git_commit",
    "finished_at_utc",
)  # fmt: skip
TRAINING_COLUMNS = (
    "run_id", "option", "role", "settings", "seed", "epoch", "steps", "seconds",
    "mean_train_loss", "alarm_loss", "n_train_samples", "n_alarm_users", "sampled_peak_rss_gb",
    "gpu_peak_memory_gb", "checkpoint_sha256", *RUNTIME_COLUMNS, *DEVICE_COLUMNS, "git_commit",
    "finished_at_utc",
)  # fmt: skip
VECTORS_COLUMNS = (
    "run_id", "option", "epoch", "fold", "users", "items", "seconds", "git_commit",
    "finished_at_utc",
)  # fmt: skip
UPDATE_COLUMNS = (
    "run_id", "option", "role", "base", "trained_week", "predicts", "learning_rate", "epochs",
    "seed", "n_new", "n_replay", "steps", "seconds", "mean_train_loss", "alarm_loss",
    "sampled_peak_rss_gb", "gpu_peak_memory_gb", "model_sha256", *RUNTIME_COLUMNS,
    *DEVICE_COLUMNS, "git_commit", "finished_at_utc",
)  # fmt: skip
# One row per (week, source, option, epoch). The sums are those of
# hmrec.recall_search.select.Sums for one week, so that any set of weeks can be pooled
# later without reading a label again: lists hold one value per quota of the ladder.
MEASURE_COLUMNS = (
    "run_id", "fold", "source", "option", "epoch", "queries", "labels", "statistic", "v_sum",
    "alone", "added", "new_hits", "new_labels", "no_history_sum", "no_history_queries", "rows",
    "unique", "score_seconds", "measure_seconds", "process_max_rss_gb", *RUNTIME_COLUMNS,
    "git_commit", "finished_at_utc",
)  # fmt: skip

SOURCE_BASE = "base"  # a base checkpoint of part B predicting the week alone
SOURCE_UPDATE = "update"  # an update chain of part C predicting the week
SOURCE_REFERENCE = "reference"  # v1's base model or v1's R6 file of v2-s2-m0


def part_table_file(paths: RecallDiagnosisPaths, table: str, part: str) -> Path:
    """{state}/results/{table}_{part}.csv: a table written by one part's job alone."""
    return paths.diagnosis_table_file(f"{table}_{part}")


def output_is_done(folder: Path) -> bool:
    """True if the output's record exists.

    Raises:
        FileExistsError: If the folder exists without its record (a half-finished output).
    """
    if RecallDiagnosisPaths.r6_record_file(folder).exists():
        return True
    if folder.exists():
        raise FileExistsError(
            f"{folder} exists without its record: a half-finished output; nothing is deleted"
        )
    return False


def verified_folder(folder: Path) -> Path:
    """The folder after checking every file's sha256 against its record.

    Raises:
        FileNotFoundError: If the record does not exist.
        ValueError: If the files differ from the record.
    """
    record = read_json(RecallDiagnosisPaths.r6_record_file(folder))
    if file_hashes(folder) != record["files"]:
        raise ValueError(f"{folder}: the files differ from their record")
    return folder


def output_record(folder: Path) -> dict[str, Any]:
    """The record of a complete output (not checked; use verified_folder before reading files)."""
    return read_json(RecallDiagnosisPaths.r6_record_file(folder))


def commit_folder(staged: Path, target: Path, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Move the staged files into `target` one by one, then write the record last.

    Args:
        staged: A folder of the run's staging area holding the output's files (no subfolder).
        target: The output's folder; it must not exist.
        fields: What the record says besides the files' sha256.

    Returns:
        The record.

    Raises:
        FileExistsError: If the target or its record exists.
        ValueError: If the staged folder holds a subfolder.
    """
    record_file = RecallDiagnosisPaths.r6_record_file(target)
    if target.exists() or record_file.exists():
        raise FileExistsError(f"{target} exists; an output is never replaced")
    files = sorted(staged.iterdir())
    if any(file.is_dir() for file in files):
        raise ValueError(f"{staged}: an output folder holds files only")
    hashes = file_hashes(staged)
    for file in files:
        move_into_place(file, target / file.name)
    if file_hashes(target) != hashes:
        raise ValueError(f"{target}: the moved files differ from the staged ones")
    # Through JSON once, so the record holds plain values only (a date becomes its text).
    plain = json.loads(json.dumps(dict(fields), default=str))
    record = {**plain, "files": hashes}
    write_record(record_file, record)
    return record
