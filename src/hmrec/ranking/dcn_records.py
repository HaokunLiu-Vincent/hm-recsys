"""The tables of phase A of DCNv2, and the book the walk and the gate report read (v2-s4-m2).

docs/proposal.md §5.12. Every job is a part job: it writes only its own tables, in
{state}/results/, each once, and its parts row last (dcn_parts_{part}.csv). A part's tables
count only once that row exists.

    dcn_sums_{part}     run, target, point, slice, queries, ap_sum (m1's columns): the sum of
                        AP@12 over the slice's queries of the target week; the point is the epoch
                        of a DCNv2 run, the trees of lgb600, 0 for a blend of the gate
    dcn_timing_{part}   one row per run, target and epoch (DCNv2 parts): the seconds of each
                        step, the loss and the rate of the epoch, the rows, the peaks, and the
                        computed cost of one model up to the epoch
    dcn_memory_{part}   each step's memory (hmrec.preranking.training_rows.MEMORY_COLUMNS)
    dcn_checks_{part}   the checks the job made
    dcn_models_{part}   each kept model and scores folder with its files' sha256
    dcn_overlap_gate    the gate: the Top-12 overlap of the two arms per seed and week
    dcn_parts_{part}    the part, its runs and targets, the machine, the device, the commit

The cost of one model up to an epoch follows m1's convention: the shared steps of its target
(the copy, the index, the moments and transform of the training rows, the panel's reading and
transform) in full, plus its own training and scoring up to the epoch, times the machine's
price. Measuring is left out, as in m1.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hmrec.csv_records import read_rows
from hmrec.preranking.search_rule import Value
from hmrec.ranking.search_records import CHECK_COLUMNS, SUM_COLUMNS, sum_rows, table_file

__all__ = ["CHECK_COLUMNS", "SUM_COLUMNS", "sum_rows", "table_file"]

SUMS, TIMING, MEMORY, CHECKS, MODELS, OVERLAP, PARTS = (
    "dcn_sums", "dcn_timing", "dcn_memory", "dcn_checks", "dcn_models", "dcn_overlap",
    "dcn_parts",
)  # fmt: skip
ALL = "all"
TIMING_COLUMNS = (
    "run", "part", "target", "seed", "epoch", "learning_rate", "mean_loss", "copy_seconds",
    "index_seconds", "prepare_seconds", "epoch_seconds", "train_seconds", "table_read_seconds",
    "transform_seconds", "score_seconds", "measure_seconds", "train_rows", "train_queries",
    "batches", "score_rows", "copied_bytes", "parameters", "process_max_rss_gb",
    "gpu_peak_memory_gb", "machine_type", "device", "num_threads", "usd_per_hour", "cost_usd",
    "git_commit", "finished_at_utc",
)  # fmt: skip
# The seconds of a model's cost up to an epoch (cost_usd = their sum / 3600 x price).
COST_SECONDS = ("copy_seconds", "index_seconds", "prepare_seconds", "train_seconds",
                "table_read_seconds", "transform_seconds", "score_seconds")  # fmt: skip
MODEL_COLUMNS = ("run", "target", "folder", "file", "sha256", "bytes")
OVERLAP_COLUMNS = ("seed", "target", "queries", "overlap_sum", "identical_queries")
PART_COLUMNS = (
    "part", "runs", "targets", "configs", "machine_type", "device", "num_threads",
    "image_digest", "git_commit", "finished_at_utc",
)  # fmt: skip


def run_name(part: str, seed: int) -> str:
    """The run of a DCNv2 training: "unit-gpu-seed42", "unit-cpu-seed42", "ref-seed43".

    The four ref parts (ref-V1 ... ref-V4) train the same three runs, one target each.
    """
    return ref_run_name(seed) if part.startswith("ref-") else f"{part}-seed{seed}"


def ref_run_name(seed: int) -> str:
    """The run of the reference settings with a seed, over the four ref parts: "ref-seed42"."""
    return f"ref-seed{seed}"


def lgb_run_name(run: str, trees: int) -> str:
    """The run of the LightGBM arm read again: "S2-f1-600"."""
    return f"{run}-{trees}"


def blend_run_name(seed: int) -> str:
    """The gate's preliminary blend of S2-f1 at 600 and one DCNv2 seed: "blend-seed42"."""
    return f"blend-seed{seed}"


@dataclass
class DcnBook:
    """The tables of the finished parts.

    Attributes:
        parts: The finished parts (their parts row exists).
        sums: (run, target, point, slice) -> (queries, ap_sum).
        timing: (run, target, epoch) -> the timing row.
        overlap: (seed, target) -> (queries, overlap_sum, identical_queries).
    """

    parts: set[str] = field(default_factory=set)
    sums: dict[tuple[str, str, int, str], tuple[int, float]] = field(default_factory=dict)
    timing: dict[tuple[str, str, int], dict[str, str]] = field(default_factory=dict)
    overlap: dict[tuple[int, str], tuple[int, int, int]] = field(default_factory=dict)

    def value(self, run: str, targets: Sequence[str], point: int, name: str = ALL) -> Value:
        """The run's pooled and weekly values at a point, of one slice.

        Raises:
            KeyError: If a target has no sums at the point.
        """
        pairs = [self.sums[(run, target, point, name)] for target in targets]
        weeks = tuple(total / queries if queries else 0.0 for queries, total in pairs)
        queries = sum(pair[0] for pair in pairs)
        pooled = sum(pair[1] for pair in pairs) / queries if queries else 0.0
        return Value(run, pooled, weeks)

    def points(self, run: str, target: str) -> list[int]:
        """The run's points with sums for the target, in order."""
        return sorted({key[2] for key in self.sums if key[0] == run and key[1] == target})


def finished_parts(results: Path) -> list[str]:
    """The parts whose parts row exists."""
    prefix = f"{PARTS}_"
    return sorted(path.stem[len(prefix) :] for path in results.glob(f"{prefix}*.csv"))


def load_dcn_book(results: Path) -> DcnBook:
    """The book of the finished parts of a results folder (a job's state or a download)."""
    book = DcnBook()
    for part in finished_parts(results):
        book.parts.add(part)
        sums = table_file(results, SUMS, part)
        if sums.exists():
            for row in read_rows(sums, SUM_COLUMNS):
                key = (row["run"], row["target"], int(row["point"]), row["slice"])
                book.sums[key] = (int(row["queries"]), float(row["ap_sum"]))
        timing = table_file(results, TIMING, part)
        if timing.exists():
            for row in read_rows(timing, TIMING_COLUMNS):
                book.timing[(row["run"], row["target"], int(row["epoch"]))] = row
        overlap = table_file(results, OVERLAP, part)
        if overlap.exists():
            for row in read_rows(overlap, OVERLAP_COLUMNS):
                book.overlap[(int(row["seed"]), row["target"])] = (
                    int(row["queries"]), int(row["overlap_sum"]), int(row["identical_queries"])
                )  # fmt: skip
    return book
