"""c1-ingest and the tick's inputs view: the anchor by construction (docs/mlops_v2.md §4.5).

    c1-ingest   writes the tick's OWN transactions file into its work state: every purchase line
                with t_dat < anchor, in the original row order (hmrec.data.asof.history_window
                over every day before the anchor; AGENTS.md §3.1), with the processed tables'
                metadata.json beside it and a record (inputs.json) of its sha256 and rows. Before
                that it runs v1's input check on the new week (the week before the anchor):
                its rows within 50%-200% of the mean of the 4 weeks before it, and a purchase on
                its first and on its last day (configs/v2/tick_monitoring.yaml). A failed check
                stops the tick with the alert input_check_failed.
    the view    every later task copies its inputs to the local disk as the v2 batch path does
                (hmrec.local_inputs, each file checked against configs/data_manifest.json),
                EXCEPT the transactions file, which comes from the tick's work state, checked
                against the tick's record. So a task cannot read a purchase on or after the
                anchor; the as-of filters of stages 2-5 still run on top, unchanged.

The two readers of later data are by design: the close's label door reads the closed week, which
lies before the anchor, inside the tick's file; a buyers-mode tick's buyers list is a frozen file
of stage 5, copied by the bootstrap.
"""

import shutil
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from hmrec.data.asof import history_window
from hmrec.data.day_index import date_to_day_index
from hmrec.data_manifest import FileEntry as InputEntry
from hmrec.local_inputs import copy_inputs, needed_inputs
from hmrec.paths import RecallDiagnosisPaths, with_inputs_root
from hmrec.tick_v2.records import read_json, utc_now, write_new_json
from hmrec.tick_v2.settings import file_sha256

TICK_INPUTS_DIR = "inputs"
TRANSACTIONS_KEY = "data/processed/transactions.parquet"
METADATA_KEY = "data/processed/metadata.json"
INPUTS_RECORD = "inputs.json"
WEEK_DAYS = 7


@dataclass(frozen=True)
class InputCheck:
    """v1's input check of the new week (the week before the anchor).

    Attributes:
        rows: The new week's purchase lines.
        previous_mean: The mean of the 4 weeks before it.
        ratio: rows / previous_mean.
        first_day_rows: The lines on its first day.
        last_day_rows: The lines on its last day.
        passed: True if the ratio is inside the band and both days hold a purchase.
        detail: What failed ("" if it passed).
    """

    rows: int
    previous_mean: float
    ratio: float
    first_day_rows: int
    last_day_rows: int
    passed: bool
    detail: str


def all_before(transactions: pl.LazyFrame, anchor: date, day_zero: date) -> pl.DataFrame:
    """Every purchase line before the anchor, in the input row order.

    history_window over every day from day zero: [day 0, anchor).
    """
    return history_window(transactions, anchor, day_zero, date_to_day_index(anchor, day_zero))


def week_rows(transactions: pl.LazyFrame, end: date, day_zero: date) -> pl.DataFrame:
    """The lines of the 7 days before `end` ([end - 7, end)), with their day."""
    return history_window(transactions, end, day_zero, WEEK_DAYS, columns=["t_dat_day"])


def input_check(
    transactions: pl.LazyFrame, anchor: date, day_zero: date, band: tuple[float, float]
) -> InputCheck:
    """v1's input check of the week before the anchor (see the module docstring).

    Args:
        transactions: The processed transactions (scan_processed_parquet).
        anchor: The tick's anchor.
        day_zero: Day 0 of t_dat_day.
        band: (the smallest, the largest) ratio of the new week's rows to the 4 weeks' mean.
    """
    new_week = week_rows(transactions, anchor, day_zero)
    counts = [
        week_rows(transactions, anchor - timedelta(days=WEEK_DAYS * k), day_zero).height
        for k in range(1, 5)
    ]
    mean = sum(counts) / len(counts)
    ratio = new_week.height / mean if mean > 0 else 0.0
    first_day = date_to_day_index(anchor - timedelta(days=WEEK_DAYS), day_zero)
    last_day = date_to_day_index(anchor - timedelta(days=1), day_zero)
    days = new_week["t_dat_day"]
    first_rows, last_rows = int((days == first_day).sum()), int((days == last_day).sum())
    problems = []
    if not band[0] <= ratio <= band[1]:
        problems.append(
            f"the new week holds {new_week.height} lines, {ratio:.3f} of the 4 weeks' "
            f"mean {mean:.1f}, outside [{band[0]}, {band[1]}]"
        )
    if first_rows == 0 or last_rows == 0:
        problems.append(
            f"the new week has no purchase on its first ({first_rows}) or last ({last_rows}) day"
        )
    return InputCheck(
        new_week.height, mean, ratio, first_rows, last_rows, not problems, "; ".join(problems)
    )


def tick_inputs_dir(work_root: Path) -> Path:
    """{work state}/inputs/: the tick's own transactions file and its record."""
    return work_root / TICK_INPUTS_DIR


def write_tick_transactions(
    rows: pl.DataFrame, metadata_file: Path, work_root: Path, fields: dict[str, Any]
) -> dict[str, Any]:
    """The tick's transactions file, the metadata beside it, and the record written LAST.

    Raises:
        FileExistsError: If the record exists (the file is written once).
    """
    folder = tick_inputs_dir(work_root)
    record_file = folder / INPUTS_RECORD
    if record_file.exists():
        raise FileExistsError("the tick's inputs are written once; the record exists")
    target = folder / TRANSACTIONS_KEY
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(target.name + ".partial")
    rows.write_parquet(staging)
    staging.rename(target)
    shutil.copyfile(metadata_file, folder / METADATA_KEY)
    record = {
        **fields,
        "transactions": {
            "key": TRANSACTIONS_KEY,
            "sha256": file_sha256(target),
            "bytes": target.stat().st_size,
            "rows": rows.height,
        },
        "metadata_sha256": file_sha256(folder / METADATA_KEY),
        "written_at_utc": utc_now(),
    }
    write_new_json(record_file, record)
    return record


def without_transactions(entries: list[InputEntry]) -> list[InputEntry]:
    """The inputs of the data manifest without the full transactions file."""
    return [entry for entry in entries if entry.path != TRANSACTIONS_KEY]


def tick_view(paths: RecallDiagnosisPaths, work_root: Path, folder: Path) -> RecallDiagnosisPaths:
    """The paths of a task with its inputs on the local disk and the TICK's transactions file.

    Args:
        paths: The task's paths (the inputs root is the mounted bucket's inputs/).
        work_root: The attempt's work state, which holds the tick's file and its record.
        folder: The local folder (configs/v2/gpu_compute.yaml, local_inputs.folder).

    Raises:
        FileNotFoundError: If c1-ingest has not written the tick's inputs.
        ValueError: If a copy differs from its manifest or the tick's record.
    """
    record = read_json(tick_inputs_dir(work_root) / INPUTS_RECORD)
    manifests = [paths.article_departments_manifest_file]
    entries = without_transactions(
        list(needed_inputs(paths.data_manifest_file, paths.r6_chain_manifest_file, manifests))
    )
    copy_inputs(paths.inputs_root, folder, entries)
    source = tick_inputs_dir(work_root) / TRANSACTIONS_KEY
    target = folder / TRANSACTIONS_KEY
    expected = str(record["transactions"]["sha256"])
    if not target.exists() or file_sha256(target) != expected:
        staging = target.with_name(target.name + ".partial")
        shutil.copyfile(source, staging)
        if file_sha256(staging) != expected:
            raise ValueError("the copy of the tick's transactions differs from its record")
        staging.replace(target)
    return with_inputs_root(paths, folder)
