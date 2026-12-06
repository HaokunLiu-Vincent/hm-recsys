"""The rows the learned arms train on and score, and the record of their unit times (v2-s3-m0).

docs/proposal.md §5.7, item 5. Both timing runs train for the target F1 on D1-D4's samples
(the nested sample with negatives_per_positive negatives per positive, a prefix of each query's
rows; hmrec.preranking.samples.nested_mask) and score F1's full table, part by part. They time
the work only: no recall is computed and no label of an F week is read (the table holds none).

This module imports neither torch nor lightgbm: both arms use it.
"""

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import polars as pl

from hmrec.csv_records import append_row
from hmrec.logging_utils import get_logger
from hmrec.memory import MemoryTracker, bytes_to_gb, read_process_peak_memory
from hmrec.preranking.columns import LABEL, QUERY_ID
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.samples import nested_mask
from hmrec.r6_search.records import part_table_file, verified_folder
from hmrec.union_search.parts import part_files
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

LOGGER = get_logger("preranking.training_rows")
SAMPLES, TABLE = "samples", "table"
TIMING_TABLE = "timing"  # timing_{arm}.csv
MEMORY_TABLE = "timing_memory"  # timing_memory_{arm}.csv: one row per step
# Memory by step (the user's addition of 2026-12-06): RSS at the step's start and end, the
# largest RSS a thread sampled every SAMPLE_SECONDS during it (a lower bound of the step's
# peak), and the process's true peak since it started, read when the step ended (it only
# grows, so a step whose value is above the previous step's caused the new peak).
SAMPLE_SECONDS = 0.2
MEMORY_COLUMNS = (
    "run_id", "arm", "step", "rows", "array_gb", "seconds", "start_rss_gb",
    "sampled_peak_rss_gb", "end_rss_gb", "process_max_rss_gb", "memory_limit_gb", "git_commit",
)  # fmt: skip
TIMING_COLUMNS = (
    "run_id", "arm", "target", "train_weeks", "negatives_per_positive", "features",
    "train_rows", "train_queries", "read_seconds", "prepare_seconds", "train_seconds",
    "epochs", "seconds_per_epoch", "train_rows_per_second", "score_rows", "score_seconds",
    "score_rows_per_second", "process_max_rss_gb", "gpu_peak_memory_gb", "library",
    *RUNTIME_COLUMNS, *DEVICE_COLUMNS, "git_commit", "finished_at_utc",
)  # fmt: skip


@dataclass(frozen=True)
class TrainingRows:
    """The training rows of the target, in week order then file order.

    Attributes:
        names: The feature columns, in the order of `values`.
        week_rows: Week -> (first row, end row) of its rows.
        query_ids: int32 [N]; a query's rows are contiguous.
        labels: int8 [N]: 1 for a positive.
        values: float32 [N, F]: the features (category codes as numbers; NaN = missing).
    """

    names: tuple[str, ...]
    week_rows: dict[str, tuple[int, int]]
    query_ids: np.ndarray
    labels: np.ndarray
    values: np.ndarray


def sample_frames(
    run: PrerankRun, week: str, names: Sequence[str], negatives: int
) -> Iterator[pl.DataFrame]:
    """The nested sample of a week, part by part (its folder checked against its record)."""
    folder = verified_folder(run.paths.prerank_output_dir(week, SAMPLES))
    columns = [QUERY_ID, LABEL, "draw", "query_positives", *names]
    for part in part_files(folder):
        yield pl.read_parquet(part, columns=columns).filter(nested_mask(negatives))


def read_training_rows(
    run: PrerankRun, weeks: Sequence[str], names: Sequence[str], negatives: int
) -> TrainingRows:
    """Every training row of the weeks (see TrainingRows)."""
    query_parts, label_parts, value_parts = [], [], []
    week_rows: dict[str, tuple[int, int]] = {}
    total = 0
    for week in weeks:
        first = total
        for frame in sample_frames(run, week, names, negatives):
            query_parts.append(frame[QUERY_ID].to_numpy().astype(np.int32))
            label_parts.append(frame[LABEL].to_numpy().astype(np.int8))
            value_parts.append(frame.select(names).cast(pl.Float32).to_numpy())
            total += frame.height
        week_rows[week] = (first, total)
    return TrainingRows(
        names=tuple(names), week_rows=week_rows, query_ids=np.concatenate(query_parts),
        labels=np.concatenate(label_parts), values=np.concatenate(value_parts),
    )  # fmt: skip


def table_parts(run: PrerankRun, week: str, names: Sequence[str]) -> Iterator[np.ndarray]:
    """The full table of a week, part by part: float32 [rows, F] of the columns `names`."""
    folder = verified_folder(run.paths.prerank_output_dir(week, TABLE))
    for part in part_files(folder):
        yield pl.read_parquet(part, columns=list(names)).cast(pl.Float32).to_numpy()


@dataclass
class Clock:
    """Seconds of the phases of a timing run."""

    read: float = 0.0
    prepare: float = 0.0
    train: float = 0.0
    score: float = 0.0
    started: float = 0.0

    def start(self) -> None:
        """Start a phase."""
        self.started = time.perf_counter()

    def lap(self) -> float:
        """Seconds since the phase started."""
        return time.perf_counter() - self.started


def timing_row(
    run: PrerankRun, arm: str, counts: dict[str, int], clock: Clock, extra: dict[str, str]
) -> dict[str, str]:
    """One row of timing_{arm}.csv.

    Args:
        run: The run.
        arm: "lightgbm", "cold_mlp_gpu" or "cold_mlp_cpu".
        counts: features, train_rows, train_queries, epochs, score_rows.
        clock: The phases' seconds.
        extra: gpu_peak_memory_gb and library (the arm's library and version).
    """
    timing = run.settings.timing
    epochs = counts["epochs"]
    return {
        "run_id": run.run_id, "arm": arm, "target": timing.target,
        "train_weeks": " ".join(timing.train_weeks),
        "negatives_per_positive": str(timing.negatives_per_positive),
        "features": str(counts["features"]), "train_rows": str(counts["train_rows"]),
        "train_queries": str(counts["train_queries"]), "read_seconds": repr(clock.read),
        "prepare_seconds": repr(clock.prepare), "train_seconds": repr(clock.train),
        "epochs": str(epochs), "seconds_per_epoch": repr(clock.train / max(epochs, 1)),
        "train_rows_per_second": repr(counts["train_rows"] * epochs / max(clock.train, 1e-9)),
        "score_rows": str(counts["score_rows"]), "score_seconds": repr(clock.score),
        "score_rows_per_second": repr(counts["score_rows"] / max(clock.score, 1e-9)),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        "gpu_peak_memory_gb": extra["gpu_peak_memory_gb"], "library": extra["library"],
        **run.runtime.columns(), **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip


def record_timing(run: PrerankRun, arm: str, row: dict[str, str]) -> None:
    """Append the row to {state}/results/timing_{arm}.csv."""
    append_row(part_table_file(run.paths, TIMING_TABLE, arm), TIMING_COLUMNS, row)


def query_count(query_ids: np.ndarray) -> int:
    """The queries of contiguous query rows."""
    return int(np.count_nonzero(np.r_[True, query_ids[1:] != query_ids[:-1]]))


@dataclass
class StepNote:
    """What a tracked step reports besides its memory: its rows and its largest array's bytes."""

    rows: int = 0
    array_bytes: int = 0


@contextmanager
def tracked_step(
    run: PrerankRun, arm: str, step: str, memory: list[dict[str, str]]
) -> Iterator[StepNote]:
    """Track the memory of a step and append its row of timing_memory_{arm}.csv to `memory`."""
    note = StepNote()
    tracker = MemoryTracker(f"{arm} {step}", LOGGER, run.base.memory.limit_gb, SAMPLE_SECONDS)
    with tracker:
        yield note
    memory.append({
        "run_id": run.run_id, "arm": arm, "step": step, "rows": str(note.rows),
        "array_gb": repr(bytes_to_gb(note.array_bytes)),
        "seconds": repr(tracker.elapsed_seconds),
        "start_rss_gb": repr(bytes_to_gb(tracker.start_rss_bytes)),
        "sampled_peak_rss_gb": repr(bytes_to_gb(tracker.peak_rss_bytes)),
        "end_rss_gb": repr(bytes_to_gb(tracker.end_rss_bytes)),
        "process_max_rss_gb": repr(bytes_to_gb(tracker.process_max_rss_bytes)),
        "memory_limit_gb": repr(run.base.memory.limit_gb), "git_commit": run.stamp.git_commit,
    })  # fmt: skip


def record_memory(run: PrerankRun, arm: str, rows: Sequence[dict[str, str]]) -> None:
    """Append the steps' rows to {state}/results/timing_memory_{arm}.csv."""
    for row in rows:
        append_row(part_table_file(run.paths, MEMORY_TABLE, arm), MEMORY_COLUMNS, row)


def rows_bytes(rows: TrainingRows) -> int:
    """The bytes of the training rows' arrays (values, labels, query ids)."""
    return int(rows.values.nbytes + rows.labels.nbytes + rows.query_ids.nbytes)
