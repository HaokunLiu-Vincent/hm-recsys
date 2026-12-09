"""The tables of phase B of DCNv2, and the book the walk and the report read (v2-s4-m2).

docs/proposal.md §5.12. Phase B writes into m2's state under names of its own, next to phase A's
tables, which it reads and never writes. Every job is a part job: it writes only its own tables,
in {state}/results/, each once, and its parts row last (dcn_search_parts_{part}.csv). A part's
tables count only once that row exists.

    dcn_search_sums_{part}      run, target, point, slice, queries, ap_sum (m1's columns); the
                                point is the epoch of a training, 0 for a blend
    dcn_search_timing_{part}    one row per training, target and epoch: phase A's columns, the
                                candidate, its configuration, and the seconds of the vocabulary
                                and of the histories
    dcn_search_memory_{part}    each step's memory
    dcn_search_checks_{part}    the checks the job made
    dcn_search_models_{part}    each kept folder's files with their sha256
    dcn_search_ids_{part}       with an item ID, per candidate and target: the vocabulary's size
                                and sha256, the training rows whose article is rare (the unknown
                                row without the dropout), and the target panel's rows and
                                positives whose article is unknown
    dcn_search_history_{part}   with the attention, per target and week: the queries, those
                                without a purchase before the week's anchor, the filled slots
    dcn_search_overlap_blends   the blends: the Top-12 overlap of DCNv2 and S2-f1 at 600 trees
    dcn_search_decisions_blends the decisions as the walk resolves them (the last part)
    dcn_search_parts_{part}     the part, its runs and targets, the machine, the device, the
                                commit

The cost of one model up to an epoch is phase A's convention (m1's): the shared steps of its
target in full (the copy, the index, the inputs, the vocabulary, the histories, the panel's
reading and transform) plus its own training and scoring up to the epoch, times the price.

This module imports neither torch nor lightgbm.
"""

from dataclasses import dataclass, field
from pathlib import Path

from hmrec.csv_records import read_rows
from hmrec.preranking.search_rule import Value
from hmrec.ranking.dcn_records import TIMING_COLUMNS as PHASE_A_TIMING_COLUMNS
from hmrec.ranking.dcn_records import DcnBook, load_dcn_book
from hmrec.ranking.search_records import CHECK_COLUMNS, SUM_COLUMNS, sum_rows, table_file

__all__ = ["CHECK_COLUMNS", "SUM_COLUMNS", "sum_rows", "table_file"]

SUMS, TIMING, MEMORY, CHECKS, MODELS = (
    "dcn_search_sums", "dcn_search_timing", "dcn_search_memory", "dcn_search_checks",
    "dcn_search_models",
)  # fmt: skip
IDS, HISTORY, OVERLAP, DECISIONS, PARTS = (
    "dcn_search_ids", "dcn_search_history", "dcn_search_overlap", "dcn_search_decisions",
    "dcn_search_parts",
)  # fmt: skip
ALL = "all"
INCUMBENT = "ref"  # the first incumbent: phase A's reference (runs ref-seed42 ...)
TIMING_COLUMNS = (
    "candidate", "config", *PHASE_A_TIMING_COLUMNS[:10], "ids_seconds", "history_seconds",
    *PHASE_A_TIMING_COLUMNS[10:],
)  # fmt: skip
COST_SECONDS = ("copy_seconds", "index_seconds", "prepare_seconds", "ids_seconds",
                "history_seconds", "train_seconds", "table_read_seconds", "transform_seconds",
                "score_seconds")  # fmt: skip
MODEL_COLUMNS = ("run", "target", "folder", "file", "sha256", "bytes")
IDS_COLUMNS = (
    "candidate", "target", "vocabulary_size", "vocabulary_sha256", "min_rows", "train_rows",
    "rare_train_rows", "rare_train_share", "panel_rows", "unknown_panel_rows",
    "unknown_panel_share", "panel_positives", "unknown_positives", "unknown_positive_share",
)  # fmt: skip
HISTORY_COLUMNS = ("target", "week", "anchor", "queries", "without_history",
                   "without_history_share", "mean_filled_slots")  # fmt: skip
OVERLAP_COLUMNS = ("run", "target", "queries", "overlap_sum", "identical_queries")
DECISION_COLUMNS = (
    "stage", "candidate", "compared_with", "mean", "reference_mean", "difference",
    "relative_difference", "weeks_above", "passes", "adopted", "config", "detail",
)  # fmt: skip
PART_COLUMNS = (
    "part", "runs", "targets", "configs", "machine_type", "device", "num_threads",
    "image_digest", "git_commit", "finished_at_utc",
)  # fmt: skip


def training_run(candidate: str, seed: int) -> str:
    """The run of one seed of a candidate: "B1-e3-seed42"; the first incumbent's "ref-seed42"."""
    return f"{candidate}-seed{seed}"


def blend_run(candidate: str, seed: int) -> str:
    """The blend of S2-f1 at 600 trees with one seed of a candidate: "blend-A2-id-seed42"."""
    return f"blend-{candidate}-seed{seed}"


@dataclass
class SearchBook(DcnBook):
    """Phase A's tables and phase B's finished parts.

    Attributes (besides DcnBook's, which hold both phases' sums and timing rows):
        search_parts: Phase B's finished parts (their parts row exists).
        ids: (candidate, target) -> the ids row.
        history: Every history row.
        search_overlap: (run, target) -> (queries, overlap_sum, identical_queries).
    """

    search_parts: set[str] = field(default_factory=set)
    ids: dict[tuple[str, str], dict[str, str]] = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)
    search_overlap: dict[tuple[str, str], tuple[int, int, int]] = field(default_factory=dict)

    def mean_value(self, name: str, runs: tuple[str, ...], targets: tuple[str, ...], point: int,
                   slice_name: str = ALL) -> Value:  # fmt: skip
        """The mean of the runs' pooled values and of their weekly values, at a point.

        Raises:
            KeyError: If a run has no sums of a target at the point.
        """
        values = [self.value(run, targets, point, slice_name) for run in runs]
        pooled = sum(value.pooled for value in values) / len(values)
        weeks = tuple(sum(value.weeks[week] for value in values) / len(values)
                      for week in range(len(targets)))  # fmt: skip
        return Value(name, pooled, weeks)


def finished_search_parts(results: Path) -> list[str]:
    """Phase B's parts whose parts row exists."""
    prefix = f"{PARTS}_"
    return sorted(path.stem[len(prefix) :] for path in results.glob(f"{prefix}*.csv"))


def load_part_tables(book: SearchBook, results: Path, part: str) -> None:
    """Add one finished part's tables to the book."""
    sums = table_file(results, SUMS, part)
    if sums.exists():
        for row in read_rows(sums, SUM_COLUMNS):
            key = (row["run"], row["target"], int(row["point"]), row["slice"])
            book.sums[key] = (int(row["queries"]), float(row["ap_sum"]))
    timing = table_file(results, TIMING, part)
    if timing.exists():
        for row in read_rows(timing, TIMING_COLUMNS):
            book.timing[(row["run"], row["target"], int(row["epoch"]))] = row
    ids = table_file(results, IDS, part)
    if ids.exists():
        for row in read_rows(ids, IDS_COLUMNS):
            book.ids[(row["candidate"], row["target"])] = row
    history = table_file(results, HISTORY, part)
    if history.exists():
        book.history += read_rows(history, HISTORY_COLUMNS)
    overlap = table_file(results, OVERLAP, part)
    if overlap.exists():
        for row in read_rows(overlap, OVERLAP_COLUMNS):
            book.search_overlap[(row["run"], row["target"])] = (
                int(row["queries"]), int(row["overlap_sum"]), int(row["identical_queries"])
            )  # fmt: skip


def load_search_book(results: Path) -> SearchBook:
    """The book of a results folder of m2's state (a job's state or a download): both phases."""
    phase_a = load_dcn_book(results)
    book = SearchBook(parts=phase_a.parts, sums=phase_a.sums, timing=phase_a.timing,
                      overlap=phase_a.overlap)  # fmt: skip
    for part in finished_search_parts(results):
        book.search_parts.add(part)
        load_part_tables(book, results, part)
    return book
