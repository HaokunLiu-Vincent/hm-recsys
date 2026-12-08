"""The tables of v2-s4-m1's search, and the book the plan reads them into (docs/proposal.md §5.11).

Every job of the search is a part job: it writes only its own tables, in {state}/results/, each
once, and its parts row last (search_parts_{part}.csv). A part's tables count only once that row
exists. A part is one run with its four targets, or one target of S0 with its three seeds.

    search_sums_{part}     run, target, point, slice, queries, ap_sum: the sum of AP@12 over the
                           slice's queries of the target week at the point (k trees)
    search_timing_{part}   one row per run, target and point: the seconds of each step, the rows,
                           the peak memory and the computed cost of the target up to the point
    search_memory_{part}   each step's memory (hmrec.preranking.training_rows.MEMORY_COLUMNS)
    search_checks_{part}   the checks the job made (the pre-ranker's order against m0, the
                           extension against its first run, the reader check)
    search_parts_{part}    the part, its runs and targets, the machine and the commit: written last

The book holds the sums of the finished parts; a run's curve is its values at every point:

    pooled(k) = sum over targets of ap_sum / sum over targets of queries   (pooled by query)
    week_w(k) = ap_sum_w / queries_w

This module imports neither torch nor lightgbm.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hmrec.csv_records import read_rows
from hmrec.preranking.search_rule import Value

SUMS, TIMING, MEMORY, CHECKS, PARTS = (
    "search_sums", "search_timing", "search_memory", "search_checks", "search_parts",
)  # fmt: skip
ALL = "all"
SUM_COLUMNS = ("run", "target", "point", "slice", "queries", "ap_sum")
TIMING_COLUMNS = (
    "run", "target", "point", "read_seconds", "dataset_seconds", "train_seconds",
    "table_read_seconds", "score_seconds", "measure_seconds", "train_rows", "train_queries",
    "columns", "score_rows", "process_max_rss_gb", "machine_type", "num_threads",
    "usd_per_hour", "cost_usd", "git_commit", "finished_at_utc",
)  # fmt: skip
CHECK_COLUMNS = ("run", "target", "check", "passed", "detail")
PART_COLUMNS = (
    "part", "runs", "targets", "configs", "machine_type", "num_threads", "image_digest",
    "git_commit", "finished_at_utc",
)  # fmt: skip
# The seconds a target's cost up to a point is made of (cost_usd = their sum / 3600 x price).
COST_SECONDS = ("read_seconds", "dataset_seconds", "train_seconds", "table_read_seconds",
                "score_seconds")  # fmt: skip


def table_file(results: Path, table: str, part: str) -> Path:
    """{results}/{table}_{part}.csv."""
    return results / f"{table}_{part}.csv"


@dataclass
class Book:
    """The sums and timing rows of the finished parts.

    Attributes:
        parts: The finished parts (their parts row exists).
        sums: (run, target, point, slice) -> (queries, ap_sum).
        timing: (run, target, point) -> the timing row.
        configs: run -> its configuration as recorded (plain values).
    """

    parts: set[str] = field(default_factory=set)
    sums: dict[tuple[str, str, int, str], tuple[int, float]] = field(default_factory=dict)
    timing: dict[tuple[str, str, int], dict[str, str]] = field(default_factory=dict)
    configs: dict[str, dict[str, object]] = field(default_factory=dict)

    def has_run(self, run: str, targets: Sequence[str]) -> bool:
        """True if every target of the run has sums."""
        found = {(key[0], key[1]) for key in self.sums}
        return all((run, target) in found for target in targets)

    def curve(self, run: str, targets: Sequence[str], slice_name: str = ALL) -> dict[int, Value]:
        """The run's value at every point (see the module docstring).

        Raises:
            KeyError: If a target or a point of the run has no sums.
        """
        first = (run, targets[0])
        points = sorted({key[2] for key in self.sums if key[:2] == first and key[3] == slice_name})
        if not points:
            raise KeyError(f"{run} has no sums of {targets[0]}")
        curve = {}
        for point in points:
            pairs = [self.sums[(run, target, point, slice_name)] for target in targets]
            queries = sum(pair[0] for pair in pairs)
            total = sum(pair[1] for pair in pairs)
            weeks = tuple(pair[1] / pair[0] if pair[0] else float("nan") for pair in pairs)
            curve[point] = Value(f"{run}@{point}", total / queries, weeks)
        return curve

    def cost_per_week(self, run: str, targets: Sequence[str], point: int) -> float:
        """The run's computed cost up to the point, the mean over the targets (USD)."""
        costs = [float(self.timing[(run, target, point)]["cost_usd"]) for target in targets]
        return sum(costs) / len(costs)


def finished_parts(results: Path) -> list[str]:
    """The parts whose parts row exists."""
    prefix = f"{PARTS}_"
    return sorted(path.stem[len(prefix) :] for path in results.glob(f"{prefix}*.csv"))


def load_book(results: Path) -> Book:
    """The book of the finished parts of the results folder (a job's state or a download)."""
    book = Book()
    for part in finished_parts(results):
        book.parts.add(part)
        for row in read_rows(table_file(results, PARTS, part), PART_COLUMNS):
            book.configs |= json.loads(row["configs"])
        for row in read_rows(table_file(results, SUMS, part), SUM_COLUMNS):
            key = (row["run"], row["target"], int(row["point"]), row["slice"])
            book.sums[key] = (int(row["queries"]), float(row["ap_sum"]))
        for row in read_rows(table_file(results, TIMING, part), TIMING_COLUMNS):
            book.timing[(row["run"], row["target"], int(row["point"]))] = row
    return book


def sum_rows(
    run: str, target: str, sums: Mapping[tuple[int, str], tuple[int, float]]
) -> list[dict[str, str]]:
    """The rows of search_sums of one run and target ((point, slice) -> (queries, ap_sum))."""
    rows = []
    for (point, slice_name), (queries, total) in sorted(sums.items()):
        rows.append({"run": run, "target": target, "point": str(point), "slice": slice_name,
                     "queries": str(queries), "ap_sum": repr(total)})  # fmt: skip
    return rows
