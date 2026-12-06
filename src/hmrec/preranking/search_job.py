"""What every run of v2-s3-m1's search shares: targets, records, tables (docs/proposal.md §5.8).

A run trains and measures its four targets one after another. Each target's outputs (the
model, and a record holding the target's sums, timing and memory rows and its R6 check) are
committed to {state}/prerank_search/{run}/{target}/ with the record written last, so a run
that stopped is resumed by running its job again: a committed target is not computed again.
Once every target is committed, the run's tables are written from the records, each once,
and the run's record row last (hmrec.preranking.search_records).

Every target is also ranked by the R6 order (tt_dot) and its Recall@300 at 1,500 compared with
m0's record (baseline_sums_{target}.csv): the table, the labels and the measure must give m0's
numbers, otherwise the job stops.

This module imports neither torch nor lightgbm.
"""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.columns import ARTICLE_IDX, DEPTH, QUERY_ID
from hmrec.preranking.measure import SUM_COLUMNS, WeekSums, start_sums, sum_rows
from hmrec.preranking.search_context import SearchRun, target_answers
from hmrec.preranking.search_inputs import TrainingIndex, read_index
from hmrec.preranking.search_measure import PartRows, add_scored, add_union, part_rows
from hmrec.preranking.search_plan import RunSpec
from hmrec.preranking.search_records import (
    MEMORY,
    RUN_COLUMNS,
    RUNS,
    SEARCH_SUM_COLUMNS,
    SUMS,
    TIMING,
    TIMING_COLUMNS,
    cost_of,
    run_row,
    table_file,
)
from hmrec.preranking.table import TT_DOT
from hmrec.preranking.training_rows import MEMORY_COLUMNS
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.parts import part_files

TABLE, SAMPLES = "table", "samples"
R6_CHECK = "r6"
RESULTS = "results"


def require_machine(run: SearchRun, machine: str, device: str) -> None:
    """A run runs on its arm's machine type and device (one per comparison).

    Raises:
        ValueError: If the job's machine type or device is another.
    """
    runtime = run.prerank.runtime
    if runtime.machine_type != machine or runtime.device != device:
        raise ValueError(f"this run runs on {machine} ({device}), not on {runtime.machine_type} "
                         f"({runtime.device})")  # fmt: skip


def target_folder(run: SearchRun, spec: RunSpec, target: str) -> Path:
    """{state}/prerank_search/{run}/{target}/: the target's committed outputs."""
    return run.paths.prerank_search_dir(spec.name, target)


def staged_folder(run: SearchRun, spec: RunSpec, target: str) -> Path:
    """A new staging folder of the target's outputs."""
    folder = run.paths.prerank_search_staging_dir(run.run_id) / spec.name / target
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def sample_folders(run: SearchRun, weeks: Sequence[str], negatives: int) -> dict[str, Path]:
    """Week -> its checked sample folder: m0's, or above m0's count the run's new draw."""
    stored = run.prerank.settings.sampling.negatives_per_positive
    folders = {}
    for week in weeks:
        if negatives <= stored:
            folder = run.prerank.paths.prerank_output_dir(week, SAMPLES)
        else:
            folder = run.paths.prerank_search_dir(f"L6-draw{negatives}-{week}", SAMPLES)
        folders[week] = verified_folder(folder)
    return folders


def training_index(run: SearchRun, target: str, negatives: int, depth: int) -> TrainingIndex:
    """The target's training rows (the four weeks before it), read once for labels and queries."""
    folders = sample_folders(run, run.settings.training_weeks(target), negatives)
    return read_index(folders, negatives, depth)


@dataclass
class TargetClock:
    """Seconds of a target's phases; train and score per point (cumulative to the point)."""

    read: float = 0.0
    prepare: float = 0.0
    table_read: float = 0.0
    measure: float = 0.0
    train: dict[int, float] = field(default_factory=dict)
    score: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoredTable:
    """What the scoring of a target's table gives: the sums per point and the R6 check."""

    sums: WeekSums
    check: str
    rows: int


def table_parts(run: SearchRun, target: str) -> list[Path]:
    """The target's table parts (the folder checked against its record)."""
    return part_files(verified_folder(run.prerank.paths.prerank_output_dir(target, TABLE)))


def read_table_part(path: Path, names: Sequence[str]) -> tuple[pl.DataFrame, np.ndarray]:
    """A table part's keys and tt_dot, and float32 [rows, F] of the columns `names`."""
    columns = list(dict.fromkeys([QUERY_ID, ARTICLE_IDX, DEPTH, TT_DOT, *names]))
    frame = pl.read_parquet(path, columns=columns)
    return frame.select(QUERY_ID, ARTICLE_IDX, DEPTH, TT_DOT), frame.select(names).cast(
        pl.Float32
    ).to_numpy()


def scored_rows(keys: pl.DataFrame, labels: WeekLabels) -> PartRows:
    """The part's rows with their label flags (hmrec.preranking.search_measure)."""
    return part_rows(keys[QUERY_ID].to_numpy(), keys[ARTICLE_IDX].to_numpy(),
                     keys[DEPTH].to_numpy(), labels)  # fmt: skip


def score_table(
    run: SearchRun,
    target: str,
    labels: WeekLabels,
    scorer: Callable[[np.ndarray, pl.DataFrame, PartRows, WeekSums, TargetClock], None],
    setup: tuple[Sequence[str], TargetClock],
) -> ScoredTable:
    """Score every part of the target's table with `scorer`, which adds the part's sums.

    Args:
        run: The job.
        target: The F week.
        labels: Its labels.
        scorer: (values float32 [rows, F], the part's keys, its rows, the sums, the clock).
        setup: (the feature columns, the clock: table_read and measure are added here).
    """
    names, clock = setup
    sums, check_sums = start_sums(labels), start_sums(labels)
    depths = run.settings.measure.final_depths
    rows = 0
    for path in table_parts(run, target):
        started = time.perf_counter()
        keys, values = read_table_part(path, names)
        clock.table_read += time.perf_counter() - started
        part = scored_rows(keys, labels)
        add_union(sums, part, depths)
        add_union(check_sums, part, depths)
        started = time.perf_counter()
        add_scored(check_sums, part, (R6_CHECK, keys[TT_DOT].to_numpy()),
                   ([run.settings.measure.depth], [run.settings.measure.k]))  # fmt: skip
        clock.measure += time.perf_counter() - started
        scorer(values, keys, part, sums, clock)
        rows += values.shape[0]
    return ScoredTable(sums, r6_check(run, target, check_sums), rows)


def r6_check(run: SearchRun, target: str, sums: WeekSums) -> str:
    """The R6 order's Recall@300 at 1,500 against m0's record of the week.

    Raises:
        ValueError: If a sum differs from m0's by more than the tolerance (relative).
    """
    measure = run.settings.measure
    path = run.prerank.paths.state_root / RESULTS / f"baseline_sums_{target}.csv"
    rows = [row for row in read_rows(path, SUM_COLUMNS) if row["order"] == "r6"
            and int(row["depth"]) == measure.depth and int(row["k"]) == measure.k]  # fmt: skip
    if len(rows) != 1:
        raise ValueError(f"m0's sums of {target} have no single R6 row at the selection's cut")
    mine = sums.top[(R6_CHECK, measure.depth, measure.k)]
    theirs = np.array([float(rows[0]["recall_sum"]), float(rows[0]["new_hits"]),
                       float(rows[0]["nohist_recall_sum"])])  # fmt: skip
    difference = np.abs(mine - theirs) / np.maximum(np.abs(theirs), 1e-300)
    if difference.max() > measure.r6_check_tolerance:
        raise ValueError(f"{target}: the R6 order gives {mine}, m0's record {theirs}")
    return f"{target} R6 order Recall@300 = m0's within {difference.max():.3g}"


def search_sum_rows(spec: RunSpec, target: str, sums: WeekSums, arm: str) -> list[dict[str, str]]:
    """The rows of search_sums_{run}.csv of a target (the point from the sums' order key)."""
    rows = []
    for row in sum_rows(target, sums):
        rows.append({"run": spec.name, "point": row["order"], **row, "order": arm})
    return rows


def timing_rows(
    run: SearchRun, spec: RunSpec, target: str, extra: Mapping[str, Any]
) -> list[dict[str, str]]:
    """One timing row per point of the target (see search_records.TIMING_COLUMNS).

    Args:
        run: The job.
        spec: The run.
        target: The F week.
        extra: clock (TargetClock), train_rows, train_queries, score_rows, gpu_peak_memory_gb,
            library, usd_per_hour.
    """
    clock: TargetClock = extra["clock"]
    now = datetime.now(UTC).replace(microsecond=0).isoformat()
    rows = []
    for point in sorted(clock.train):
        train, score = clock.train[point], clock.score.get(point, 0.0)
        row = {
            "run": spec.name, "arm": spec.arm, "target": target, "point": str(point),
            "read_seconds": repr(clock.read), "prepare_seconds": repr(clock.prepare),
            "train_seconds": repr(train), "table_read_seconds": repr(clock.table_read),
            "score_seconds": repr(score), "measure_seconds": repr(clock.measure),
            "train_rows": str(extra["train_rows"]), "train_queries": str(extra["train_queries"]),
            "train_rows_per_second": repr(extra["train_rows"] / max(train, 1e-9)),
            "score_rows": str(extra["score_rows"]),
            "score_rows_per_second": repr(extra["score_rows"] / max(score, 1e-9)),
            "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
            "gpu_peak_memory_gb": str(extra["gpu_peak_memory_gb"]),
            "machine_type": run.prerank.runtime.machine_type,
            "usd_per_hour": repr(extra["usd_per_hour"]), "library": str(extra["library"]),
            "git_commit": run.prerank.stamp.git_commit, "finished_at_utc": now,
        }  # fmt: skip
        row["cost_usd"] = repr(cost_of(row))
        rows.append({column: row[column] for column in TIMING_COLUMNS})
    return rows


def committed_target(run: SearchRun, spec: RunSpec, target: str) -> dict[str, Any] | None:
    """The record of a committed target (None if it is not committed)."""
    folder = target_folder(run, spec, target)
    return output_record(folder) if output_is_done(folder) else None


def commit_target(
    run: SearchRun, spec: RunSpec, target: str, outputs: tuple[Path, dict[str, Any]]
) -> dict[str, Any]:
    """Commit the target's staged files with its record (written last); return the record."""
    staged, record = outputs
    return commit_folder(staged, target_folder(run, spec, target),
                         {**record, "run": spec.name, "target": target,
                          "run_id": run.run_id})  # fmt: skip


def finish_run(run: SearchRun, spec: RunSpec, records: Sequence[Mapping[str, Any]]) -> None:
    """Write the run's tables from its targets' records, each once; the record row last."""
    results = run.paths.state_root / RESULTS
    tables = (("sums", SUMS, SEARCH_SUM_COLUMNS), ("timing", TIMING, TIMING_COLUMNS),
              ("memory", MEMORY, MEMORY_COLUMNS))  # fmt: skip
    for key, table, columns in tables:
        rows = [row for record in records for row in record[key]]
        if rows:
            write_new_table(table_file(results, table, spec.name), columns, rows)
    targets = [str(record["target"]) for record in records]
    row = run_row(spec, targets, run.prerank.runtime, run.prerank.stamp.git_commit)
    write_new_table(table_file(results, RUNS, spec.name), RUN_COLUMNS, [row])


def run_targets(
    run: SearchRun, spec: RunSpec, compute: Callable[[str], tuple[Path, dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Every target, committed one after another (a committed one is not computed again)."""
    records = []
    for target in run.settings.targets:
        record = committed_target(run, spec, target)
        if record is None:
            record = commit_target(run, spec, target, compute(target))
        records.append(record)
    return records


def record_json(value: object) -> object:
    """A JSON-safe copy of a record field (numpy numbers as Python numbers)."""
    return json.loads(json.dumps(value, default=float))


def answers_labels(run: SearchRun, spec: RunSpec, target: str) -> WeekLabels:
    """The target's labels, the read recorded first in label_access_{run}.csv."""
    return target_answers(run, spec, target).labels
