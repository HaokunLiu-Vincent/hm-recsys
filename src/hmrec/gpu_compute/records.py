"""The records of the benchmarks of v2-s1-m2: their tables and their outputs.

Tables (in {state}/results/, one row per event, appended, never edited):

    gpu_bench.csv        one row per benchmark step: what ran, on which device, how
                         long, the peaks of memory and GPU memory, its output and
                         the runtime record (RUNTIME_COLUMNS and DEVICE_COLUMNS)
    gpu_equivalence.csv  one row per (comparison, cutoff): hmrec.gpu_compute.equivalence
    local_inputs.csv     part C: the copy of the inputs to the local disk, and the
                         time to read each file through the mount and from the copy
    gpu_smoke.csv        one row per check of the GPU smoke test

Outputs ({state}/gpu_bench/<name>/): written in a staging folder, moved file by file
(a mounted bucket cannot rename a folder), and complete only when their record.json,
moved last, is there. An output that exists is never written again.

This module imports neither torch nor lightgbm.
"""

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hmrec.csv_records import append_row
from hmrec.locks import file_sha256
from hmrec.recall_diagnosis.records import move_into_place
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS, V2Runtime

BENCH_TABLE = "gpu_bench"
EQUIVALENCE_TABLE = "gpu_equivalence"
LOCAL_INPUTS_TABLE = "local_inputs"
SMOKE_TABLE = "gpu_smoke"
RECORD_FILE = "record.json"

BENCH_COLUMNS: tuple[str, ...] = (
    "run_id",
    "benchmark",
    "step",
    "fold",
    "channel",
    "arm",
    "device",
    "seconds",
    "step_seconds",
    "load_seconds",
    "process_max_rss_gb",
    "gpu_peak_memory_gb",
    "rows",
    "output",
    "sha256",
    "detail",
    *RUNTIME_COLUMNS,
    *[column for column in DEVICE_COLUMNS if column != "device"],
    "git_commit",
    "finished_at_utc",
)
LOCAL_INPUTS_COLUMNS: tuple[str, ...] = (
    "run_id",
    "what",
    "file",
    "bytes",
    "seconds",
    "detail",
    "machine_type",
    "num_threads",
    "git_commit",
)
SMOKE_COLUMNS: tuple[str, ...] = (
    "run_id",
    "check",
    "value",
    "ok",
    "machine_type",
    "image_digest",
    "git_commit",
)


def utc_now() -> str:
    """The time as recorded in the tables (UTC, seconds)."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def runtime_fields(runtime: V2Runtime) -> dict[str, str]:
    """The runtime record of a bench row: RUNTIME_COLUMNS and the device columns.

    "device" is left out: a bench row's device is where its STEP ran (a step of a
    GPU job may run on the CPU), written by the step itself.
    """
    fields = {**runtime.columns(), **runtime.device_columns()}
    return {key: value for key, value in fields.items() if key in BENCH_COLUMNS and key != "device"}


def append_bench_row(table: Path, fields: Mapping[str, str]) -> None:
    """Append one row of gpu_bench.csv (the columns of BENCH_COLUMNS, in that order)."""
    append_row(table, BENCH_COLUMNS, {column: fields[column] for column in BENCH_COLUMNS})


def output_is_done(output: Path) -> bool:
    """True if the output folder holds its record (moved last, so the output is complete)."""
    return (output / RECORD_FILE).is_file()


def commit_output(staged: Path, output: Path, record: Mapping[str, Any]) -> None:
    """Move the staged files into the output folder one by one; the record goes last.

    Args:
        staged: The staging folder of the step (files directly in it).
        output: The final folder (bench_output_dir).
        record: What the step ran and produced; written as record.json, with the
            sha256 of every file.

    Raises:
        FileExistsError: If the output is complete already, or a file exists there.
    """
    if output_is_done(output):
        raise FileExistsError(f"{output} is complete already; an output is never written again")
    files = sorted(path for path in staged.iterdir() if path.is_file())
    hashes = {path.name: file_sha256(path) for path in files}
    for path in files:
        move_into_place(path, output / path.name)
    record_text = json.dumps({**record, "files": hashes}, indent=2, sort_keys=True, default=str)
    staged_record = staged / RECORD_FILE
    staged_record.write_text(record_text + "\n", encoding="utf-8")
    move_into_place(staged_record, output / RECORD_FILE)


def verified_output_file(output: Path, name: str) -> Path:
    """A file of a complete output, after its sha256 was compared with the record.

    Raises:
        FileNotFoundError: If the output is not complete.
        ValueError: If the file's sha256 is not the recorded one.
    """
    if not output_is_done(output):
        raise FileNotFoundError(f"{output} is not complete (no {RECORD_FILE})")
    recorded = json.loads((output / RECORD_FILE).read_text(encoding="utf-8"))["files"]
    path = output / name
    if recorded.get(name) != file_sha256(path):
        raise ValueError(f"{path}: sha256 differs from its record")
    return path


def verified_output_dir(output: Path) -> Path:
    """A complete output folder, after the sha256 of every recorded file was compared.

    Raises:
        FileNotFoundError: If the output is not complete.
        ValueError: If a file's sha256 is not the recorded one.
    """
    if not output_is_done(output):
        raise FileNotFoundError(f"{output} is not complete (no {RECORD_FILE})")
    recorded = json.loads((output / RECORD_FILE).read_text(encoding="utf-8"))["files"]
    for name in recorded:
        verified_output_file(output, name)
    return output
