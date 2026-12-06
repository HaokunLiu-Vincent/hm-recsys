"""The tables of v2-s3-m1's search: written by its jobs, read by its plan (docs/proposal.md §5.8).

Each run is one job's part and writes only its own tables in {state}/results/, each once:

    search_sums_{run}.csv     the measure's sums per (target, point, depth, K): m0's columns
                              (hmrec.preranking.measure.SUM_COLUMNS) with `run` and `point`
                              (trees or epochs; 0 for a draw or an untrained order)
    search_timing_{run}.csv   per (target, point): the seconds of reading, preparing, training
                              (to the point), reading the target's table and scoring (one model
                              at the point), the rows per second, the peaks and the computed cost
    search_memory_{run}.csv   per (target, step): the memory of each step (as m0's tables)
    search_runs_{run}.csv     the run's record, ONE row, written last: the run is finished
    label_access_{run}.csv    every read of a target's labels, recorded first

The values of a run (hmrec.preranking.search_plan.RunResult) are read from its sums: per week
Recall@K = recall_sum / queries, pooled over the targets = sum of recall_sum / sum of queries
(every query of the week in the denominator, as in m0).

This module imports neither torch nor lightgbm.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from hmrec.cloud_costs import V2CloudConfig
from hmrec.csv_records import read_rows
from hmrec.preranking.measure import SUM_COLUMNS
from hmrec.preranking.search_plan import R6_ORDER, RRF, RunResult, RunSpec
from hmrec.preranking.search_rule import Value
from hmrec.v2_runtime import V2Runtime

SUMS, TIMING, MEMORY, RUNS = "search_sums", "search_timing", "search_memory", "search_runs"
SEARCH_SUM_COLUMNS = ("run", "point", *SUM_COLUMNS)
TIMING_COLUMNS = (
    "run", "arm", "target", "point", "read_seconds", "prepare_seconds", "train_seconds",
    "table_read_seconds", "score_seconds", "measure_seconds", "train_rows", "train_queries",
    "train_rows_per_second", "score_rows", "score_rows_per_second", "process_max_rss_gb",
    "gpu_peak_memory_gb", "machine_type", "usd_per_hour", "cost_usd", "library", "git_commit",
    "finished_at_utc",
)  # fmt: skip
RUN_COLUMNS = ("run", "stage", "arm", "config", "targets", "machine_type", "thread_setting",
               "num_threads", "image_digest", "git_commit", "finished_at_utc")  # fmt: skip
# m0's untrained orders in its sums (baseline_sums_{week}.csv: order), by arm name.
M0_ORDERS = {RRF: "rrf", R6_ORDER: "r6"}


def table_file(results: Path, table: str, run: str) -> Path:
    """{results}/{table}_{run}.csv."""
    return results / f"{table}_{run}.csv"


def finished_runs(results: Path) -> set[str]:
    """The runs whose record row exists (search_runs_{run}.csv)."""
    prefix = f"{RUNS}_"
    return {path.stem.removeprefix(prefix) for path in results.glob(f"{prefix}*.csv")}


def week_values(rows: Sequence[Mapping[str, str]], targets: Sequence[str]) -> Value | None:
    """The Value of the rows of one (point, depth, K): one row per target, in targets' order."""
    by_week = {row["week"]: row for row in rows}
    if sorted(by_week) != sorted(targets) or len(rows) != len(targets):
        return None
    sums = [float(by_week[week]["recall_sum"]) for week in targets]
    queries = [int(by_week[week]["queries"]) for week in targets]
    weeks = tuple(total / count for total, count in zip(sums, queries, strict=True))
    first = rows[0]
    name = f"{first['run']}@{first['point']}" if "run" in first else ""
    return Value(name, sum(sums) / sum(queries), weeks)


def run_result(name: str, rows: Sequence[Mapping[str, str]], targets: Sequence[str]) -> RunResult:
    """A run's values from its sums rows.

    Raises:
        ValueError: If a (point, depth, K) does not have exactly one row per target.
    """
    groups: dict[tuple[int, int, int], list[Mapping[str, str]]] = {}
    for row in rows:
        key = (int(row["point"]), int(row["depth"]), int(row["k"]))
        groups.setdefault(key, []).append(row)
    values = {}
    for key, group in groups.items():
        value = week_values(group, targets)
        if value is None:
            raise ValueError(f"{name} {key}: the rows do not cover the targets {targets} once")
        values[key] = value
    return RunResult(name, values)


def load_finished(results: Path, targets: Sequence[str]) -> tuple[dict[str, RunResult], set[str]]:
    """(The finished runs' values, by run; every finished run's name)."""
    done = finished_runs(results)
    values = {}
    for name in sorted(done):
        rows = read_rows(table_file(results, SUMS, name), SEARCH_SUM_COLUMNS)
        if rows:
            values[name] = run_result(name, rows, targets)
    return values, done


def m0_baselines(
    m0_results: Path, targets: Sequence[str], depths: Sequence[int], k: int
) -> dict[str, dict[int, Value]]:
    """The untrained orders' Recall@K at each depth, pooled over the targets (m0's sums).

    Raises:
        ValueError: If a week's sums lack an order or a depth.
    """
    rows = []
    for week in targets:
        rows += read_rows(m0_results / f"baseline_sums_{week}.csv", SUM_COLUMNS)
    baselines: dict[str, dict[int, Value]] = {}
    for arm, order in M0_ORDERS.items():
        baselines[arm] = {}
        for depth in depths:
            group = [row for row in rows if row["order"] == order and int(row["depth"]) == depth
                     and int(row["k"]) == k]  # fmt: skip
            value = week_values(group, targets)
            if value is None:
                raise ValueError(f"m0's sums lack {order} at depth {depth}, K {k}")
            baselines[arm][depth] = Value(f"{arm}@{depth}", value.pooled, value.weeks)
    return baselines


def usd_per_hour(prices: V2CloudConfig, runtime: V2Runtime) -> float:
    """The price of one hour of the job's machine type with its accelerators.

    Raises:
        ValueError: If the machine type or its accelerator has no price.
    """
    machine = prices.prices.get(runtime.machine_type)
    if machine is None or machine.usd_per_hour is None:
        raise ValueError(f"configs/v2/cloud.yaml has no price for {runtime.machine_type}")
    total = machine.usd_per_hour
    if runtime.accelerator_count:
        accelerator = prices.accelerators.get(runtime.accelerator)
        if accelerator is None or accelerator.usd_per_hour is None:
            raise ValueError(f"configs/v2/cloud.yaml has no price for {runtime.accelerator}")
        total += runtime.accelerator_count * accelerator.usd_per_hour
    return total


TIMED_SECONDS = ("read_seconds", "prepare_seconds", "train_seconds", "table_read_seconds",
                 "score_seconds")  # fmt: skip


def cost_of(row: Mapping[str, str]) -> float:
    """The computed cost of a timing row: its timed seconds / 3600 x the hour's price.

    The measuring is left out: it is the same for every arm.
    """
    seconds = sum(float(row[name]) for name in TIMED_SECONDS)
    return seconds / 3600 * float(row["usd_per_hour"])


def arm_costs(
    results: Path, points: Mapping[str, tuple[str, int]], untrained_from: str
) -> dict[str, float]:
    """Each arm's cost per week, mean over the targets.

    Args:
        results: The state's results folder.
        points: Trained arm -> (its final run, its point): the run's timing rows at the point.
        untrained_from: The run whose timing rows hold the untrained orders (arm rrf, r6_order).

    Returns:
        Arm -> USD per week; an arm whose rows do not exist yet is left out.
    """
    costs = {}
    for arm, (run, point) in points.items():
        rows = [row for row in read_rows(table_file(results, TIMING, run), TIMING_COLUMNS)
                if int(row["point"]) == point]  # fmt: skip
        if rows:
            costs[arm] = sum(cost_of(row) for row in rows) / len(rows)
    rows = read_rows(table_file(results, TIMING, untrained_from), TIMING_COLUMNS)
    for arm in M0_ORDERS:
        mine = [row for row in rows if row["arm"] == arm]
        if mine:
            costs[arm] = sum(cost_of(row) for row in mine) / len(mine)
    return costs


def run_row(
    run: RunSpec, targets: Sequence[str], runtime: V2Runtime, commit: str
) -> dict[str, str]:
    """The run's record row (search_runs_{run}.csv)."""
    columns = runtime.columns()
    return {
        "run": run.name, "stage": run.stage, "arm": run.arm,
        "config": json.dumps(asdict(run.config), sort_keys=True),
        "targets": " ".join(targets), "machine_type": runtime.machine_type,
        "thread_setting": columns["thread_setting"], "num_threads": columns["num_threads"],
        "image_digest": columns["image_digest"], "git_commit": commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
