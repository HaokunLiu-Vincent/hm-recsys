"""The comparisons of m1's acceptance (docs/mlops_v2.md §14.1; configs/v2/tick.yaml, acceptance).

Three parts, each a job of its own on the pipeline state (scripts/v2_tick.py --compare):

    t4      after the T4 tick: its folders against stage 5 m0's T4 (row 1, exact; the four
            float-sum columns within float_sums_relative), and the tick's structure (row 6:
            every unit done once; the run after the injected failure skipped every finished
            unit, and o5-shard every finished step)
    close   after the close-only tick: c2-evaluate's AP@12 sums of T4 against stage 5's one
            evaluation (rows 2 and 3), C's scores and the blend's Top-12 reported (row 2), and
            c3-samples' T4 samples against v2-s5-m2's (row 4, exact)
    chains  after the close-only tick: the chains' updates on T4 against v2-s5-m2's K models
            (row 5, hmrec.tick_v2.compare_chains, torch side)

Each part writes results/acceptance_<part>.csv of the pipeline state once: one row per compared
item, its rule, what was measured, and "yes", "no" or "reported". A part with a "no" ends with an
error after its table is written: a rule that fails stops the milestone (nothing is tuned or run
again with other settings). A file that differs from its own record, or a missing output, is not a
comparison: it raises before anything is written.

How a folder is compared: by its record's sha256 of every file. Where one differs, a parquet part
is compared by its rows (exact but for the float-sum columns, within the tolerance, NaN where the
other is NaN), an .npy array exactly, and any other file (a model) not at all: it fails.

This module computes nothing of the system and reads no label: c2-evaluate's values are a table of
the close-only tick. It loads neither torch nor lightgbm.
"""

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from hmrec.csv_records import read_rows
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.tick_v2.guard import CLOSE_ONLY, OPEN, attempt_closed, superseded
from hmrec.tick_v2.layout import PipelineState, state_root_of
from hmrec.tick_v2.records import (
    DONE,
    FAILED,
    SKIPPED,
    read_json,
    task_rows,
    utc_now,
)
from hmrec.tick_v2.settings import TickSettings, file_sha256
from hmrec.union_search.parts import part_files

# m1's parts, then m2's (hmrec.tick_v2.compare_full; full-chains is m1's chains part on the
# full-customer K tick).
# full-k2 is the rule of full-k that replaced the first one after the smoke's result (2026-12-19);
# full-check7 is the corrected rule of check7, on its committed outputs (2026-12-22).
# repeat-k is m3's: one week trained twice inside the tick (hmrec.tick_v2.compare_repeat).
# remade-chains is for m4's drill 7 (hmrec.tick_v2.compare_remade), built in m3.
# repeat-smoke is v2-s6-m5's: its smoke beside m3's (hmrec.tick_v2.compare_smoke).
PARTS = ("t4", "close", "chains", "full-t4", "full-close", "full-chains", "full-k", "releases",
         "check7", "full-k2", "full-check7", "repeat-k", "remade-chains",
         "repeat-smoke")  # fmt: skip
ACCEPTANCE_COLUMNS: tuple[str, ...] = (
    "part", "row", "compared", "against", "rule", "measured", "passed", "written_at_utc",
)  # fmt: skip
YES, NO, REPORTED = "yes", "no", "reported"
KEYS = ("query_id", "article_idx")
VALUE_COLUMNS = ("week", "kind", "name", "slice", "count", "total", "value")
# The tables of o5-shard's steps in the work state: part C's candidates and stage 4's week.
STEP_TABLES = ("frozen_generation", "prerank_generation")
STEP_TABLE_COLUMNS = ("run_id", "step")  # the two columns step_outcome reads


@dataclass(frozen=True)
class ChainRule:
    """The label-free chain rule of docs/mlops_v2.md §9.4 for one chain."""

    min_correlation: float
    max_mean_abs_difference: float


@dataclass(frozen=True)
class AcceptanceSettings:
    """configs/v2/tick.yaml, acceptance (see the config for every field)."""

    float_columns: tuple[str, ...]
    float_tolerance: float
    gpu_tolerance: float
    other_tolerance: float
    records: Mapping[str, str]
    t4_files: tuple[str, ...]
    t4_folders: tuple[str, ...]
    same_as: tuple[tuple[str, str], ...]
    reported: Mapping[str, str]
    closed_week: str
    values_table: str
    evaluation_table: str
    gpu_orders: tuple[str, ...]
    other_orders: tuple[str, ...]
    stage_kinds: tuple[str, ...]
    samples: tuple[str, ...]
    chain_rules: Mapping[str, ChainRule]
    reference: Mapping[str, str]


def load_acceptance(config_file: Path) -> AcceptanceSettings:
    """The acceptance section of configs/v2/tick.yaml."""
    section = yaml.safe_load(config_file.read_text(encoding="utf-8"))["acceptance"]
    chains = section["chain_without_labels"]
    exact = section["t4_exact"]
    return AcceptanceSettings(
        float_columns=tuple(section["float_sum_columns"]),
        float_tolerance=float(section["float_sums_relative"]),
        gpu_tolerance=float(section["gpu_sums_relative"]),
        other_tolerance=float(section["sums_if_inputs_differ"]),
        records=dict(section["records"]),
        t4_files=tuple(exact["files"]),
        t4_folders=tuple(exact["folders"]),
        same_as=tuple((pair["mine"], pair["theirs"]) for pair in exact["same_as"]),
        reported=dict(section["t4_reported"]),
        closed_week=str(section["closed_week"]),
        values_table=str(section["values_table"]),
        evaluation_table=str(section["evaluation_table"]),
        gpu_orders=tuple(section["gpu_orders"]),
        other_orders=tuple(section["other_orders"]),
        stage_kinds=tuple(section["stage_kinds"]),
        samples=tuple(section["samples"]),
        chain_rules={
            name: ChainRule(
                float(chains[name]["min_correlation"]),
                float(chains[name]["max_mean_abs_difference"]),
            )
            for name in ("r6", "r12")
        },  # fmt: skip
        reference=dict(chains["reference"]),
    )


@dataclass(frozen=True)
class Outcome:
    """A comparison's result: passed, and what was measured (in words and numbers)."""

    passed: bool
    measured: str


# ---------------------------------------------------------------- pure comparisons


def relative_difference(mine: float, theirs: float) -> float:
    """|mine - theirs| / |theirs| (0 when both are equal)."""
    if mine == theirs:
        return 0.0
    return abs(mine - theirs) / max(abs(theirs), 1e-300)


def float_gap(mine: np.ndarray, theirs: np.ndarray) -> tuple[bool, int, float]:
    """(NaN in the same places, values not bit-equal, largest |mine - theirs| / max(1, |theirs|)).

    Args:
        mine: float [rows]: this tick's values.
        theirs: float [rows]: the record's values, in the same order.
    """
    a, b = mine.astype(np.float64), theirs.astype(np.float64)
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if not np.array_equal(nan_a, nan_b):
        return False, 0, 0.0
    present = ~nan_a
    differing = int(np.count_nonzero(a[present] != b[present]))
    if not present.any():
        return True, differing, 0.0
    gaps = np.abs(a[present] - b[present]) / np.maximum(1.0, np.abs(b[present]))
    return True, differing, float(gaps.max())


def compare_frames(
    mine: pl.DataFrame, theirs: pl.DataFrame, float_columns: Sequence[str], tolerance: float
) -> Outcome:
    """Two parts: the same schema and rows, exact but for the float-sum columns (row 1's rule)."""
    if mine.schema != theirs.schema or mine.height != theirs.height:
        return Outcome(False, f"schema or rows differ ({mine.height} against {theirs.height})")
    exact = [name for name in mine.columns if name not in float_columns]
    unequal = [name for name in exact
               if not mine.select(name).equals(theirs.select(name), null_equal=True)]  # fmt: skip
    if unequal:
        return Outcome(False, f"columns not equal: {unequal}")
    differing, largest = 0, 0.0
    for name in [name for name in float_columns if name in mine.columns]:
        same_nan, count, gap = float_gap(mine[name].to_numpy(), theirs[name].to_numpy())
        if not same_nan:
            return Outcome(False, f"{name}: a value is missing in one part and not the other")
        differing, largest = differing + count, max(largest, gap)
    passed = largest <= tolerance
    return Outcome(passed, f"float sums not bit-equal {differing}, largest {largest!r}")


def compare_file(
    mine: Path, theirs: Path, float_columns: Sequence[str], tolerance: float
) -> Outcome:
    """Two files whose sha256 differ: a parquet part by its rows, an array exactly, else fails."""
    if mine.suffix == ".parquet":
        return compare_frames(pl.read_parquet(mine), pl.read_parquet(theirs), float_columns,
                              tolerance)  # fmt: skip
    if mine.suffix == ".npy":
        equal = np.array_equal(np.load(mine, allow_pickle=False),
                               np.load(theirs, allow_pickle=False), equal_nan=True)  # fmt: skip
        return Outcome(equal, "array equal" if equal else "array differs")
    return Outcome(False, f"{mine.name}: sha256 differs")


def compare_folders(
    mine: Path, theirs: Path, float_columns: Sequence[str], tolerance: float
) -> Outcome:
    """Two committed folders (see the module docstring).

    Raises:
        FileNotFoundError, ValueError: If a folder is missing or differs from its own record.
    """
    mine_files = output_record(verified_folder(mine))["files"]
    their_files = output_record(verified_folder(theirs))["files"]
    if sorted(mine_files) != sorted(their_files):
        return Outcome(False, f"files differ: {sorted(mine_files)} against {sorted(their_files)}")
    differing = [name for name in sorted(mine_files) if mine_files[name] != their_files[name]]
    if not differing:
        return Outcome(True, f"{len(mine_files)} files, every sha256 equal")
    outcomes = [compare_file(mine / name, theirs / name, float_columns, tolerance)
                for name in differing]  # fmt: skip
    details = "; ".join(f"{name}: {outcome.measured}"
                        for name, outcome in zip(differing, outcomes, strict=True))  # fmt: skip
    equal = len(mine_files) - len(differing)
    return Outcome(all(outcome.passed for outcome in outcomes),
                   f"{equal} of {len(mine_files)} files sha256-equal; {details}")  # fmt: skip


def compare_step_files(mine: Path, theirs: Path) -> Outcome:
    """Two step files with their records <stem>.json (sha256): equal by sha256, else by rows.

    Raises:
        ValueError: If a file differs from its own record.
    """
    shas = []
    for file in (mine, theirs):
        recorded = str(read_json(file.with_suffix(".json"))["sha256"])
        if file_sha256(file) != recorded:
            raise ValueError(f"{file} differs from its record")
        shas.append(recorded)
    if shas[0] == shas[1]:
        return Outcome(True, f"sha256 equal ({shas[0]})")
    return compare_file(mine, theirs, (), 0.0)


def dot_agreement(first: np.ndarray, second: np.ndarray) -> tuple[float, float, float]:
    """(Pearson correlation, mean |a - b| / mean |a|, max |a - b|) over the pairs present in both.

    Args:
        first: float [pairs]: the reference's dot products (NaN: a pair without a vector).
        second: float [pairs]: the remade ones, in the same order.

    Raises:
        ValueError: If the arrays differ in length or in their missing pairs.
    """
    if first.shape != second.shape:
        raise ValueError("the two dot arrays differ in length")
    a, b = first.astype(np.float64), second.astype(np.float64)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        raise ValueError("the two dot arrays differ in their missing pairs")
    present = ~np.isnan(a)
    a, b = a[present], b[present]
    gaps = np.abs(a - b)
    return float(np.corrcoef(a, b)[0, 1]), float(gaps.mean() / np.abs(a).mean()), float(gaps.max())


def ordered_lists_share(first: pl.DataFrame, second: pl.DataFrame, by: str) -> float:
    """The share of queries whose two lists hold the same articles in the same order of `by`."""
    a = first.sort("query_id", by).group_by("query_id").agg(pl.col("article_idx").alias("a"))
    b = second.sort("query_id", by).group_by("query_id").agg(pl.col("article_idx").alias("b"))
    joined = a.join(b, on="query_id", how="full", coalesce=True)
    same = joined.filter(pl.col("a") == pl.col("b")).height
    return same / max(joined.height, 1)


def acceptance_row(
    part: str, row: str, pair: tuple[str, str], rule: str, outcome: Outcome | str
) -> dict[str, str]:
    """One row of acceptance_<part>.csv; a plain string is a reported value."""
    compared, against = pair
    if isinstance(outcome, str):
        measured, passed = outcome, REPORTED
    else:
        measured, passed = outcome.measured, YES if outcome.passed else NO
    return {"part": part, "row": row, "compared": compared, "against": against, "rule": rule,
            "measured": measured, "passed": passed}  # fmt: skip


# ---------------------------------------------------------------- where the ticks are


@dataclass(frozen=True)
class Attempt:
    """A closed attempt of the pipeline state: its anchor, number and work state's root."""

    anchor: date
    attempt: int
    work_root: Path


def closed_attempt(settings: TickSettings, state: PipelineState, anchor: date) -> Attempt:
    """The attempt of the tick at `anchor` that closed (published, or a close-only tick done).

    A superseded attempt is skipped: it closed by a person's decision, not by its tick.

    Raises:
        ValueError: If no attempt at the anchor is closed.
    """
    kind = CLOSE_ONLY if settings.is_close_only(state.root.name, anchor) else OPEN
    for attempt in reversed(state.attempts(anchor)):
        if superseded(state, anchor, attempt):
            continue  # closed by a person's decision, not by its tick: never compared
        if attempt_closed(state, anchor, attempt, kind):
            record = read_json(state.attempt_file(anchor, attempt))
            return Attempt(anchor, attempt, state_root_of(state.root, str(record["work_state"])))
    raise ValueError(f"no attempt at {anchor} is closed: the tick has not ended")


def record_root(state: PipelineState, acceptance: AcceptanceSettings, name: str) -> Path:
    """The root of a record's state (acceptance.records), read, never written."""
    return state_root_of(state.root, acceptance.records[name])


# ---------------------------------------------------------------- part t4


def t4_rows(
    state: PipelineState, acceptance: AcceptanceSettings, tick: Attempt
) -> list[dict[str, str]]:
    """Row 1: the T4 tick's files and folders against stage 5 m0's."""
    theirs_root = record_root(state, acceptance, "t4_week")
    rule = f"exact (the four float-sum columns within {acceptance.float_tolerance:g} relative)"
    rows = []
    for name in acceptance.t4_files:
        outcome = compare_step_files(tick.work_root / name, theirs_root / name)
        rows.append(acceptance_row("t4", "1", (name, acceptance.records["t4_week"]), rule, outcome))
    pairs = [(name, name) for name in acceptance.t4_folders] + list(acceptance.same_as)
    for mine, theirs in pairs:
        outcome = compare_folders(tick.work_root / mine, theirs_root / theirs,
                                  acceptance.float_columns, acceptance.float_tolerance)  # fmt: skip
        against = f"{acceptance.records['t4_week']}/{theirs}"
        rows.append(acceptance_row("t4", "1", (mine, against), rule, outcome))
    return rows


def unit_runs(rows: Sequence[Mapping[str, str]]) -> dict[str, list[str]]:
    """Each unit's statuses in the order of the table."""
    found: dict[str, list[str]] = {}
    for row in rows:
        found.setdefault(row["unit"], []).append(row["status"])
    return found


def unit_problem(statuses: Sequence[str]) -> str:
    """What breaks the rule in a unit's statuses ("" if nothing: done once, then only skipped)."""
    if statuses.count(DONE) != 1:
        return f"done {statuses.count(DONE)} times"
    after = statuses[statuses.index(DONE) + 1 :]
    if any(status != SKIPPED for status in after):
        return f"{after} after it was done"
    return ""


def structure_outcome(
    rows: Sequence[Mapping[str, str]], injected: Sequence[Mapping[str, Any]]
) -> Outcome:
    """Row 6 from the attempt's rows of tasks.csv and its failed records.

    Every unit is done exactly once and only skipped after that (so a unit that failed was done
    in a later run, and no finished unit was computed again), and a failure was injected.
    """
    runs = unit_runs(rows)
    problems = {unit: unit_problem(statuses) for unit, statuses in runs.items()}
    wrong = {unit: problem for unit, problem in problems.items() if problem}
    failed = sorted(unit for unit, statuses in runs.items() if FAILED in statuses)
    skipped = sum(statuses.count(SKIPPED) for statuses in runs.values())
    passed = not wrong and bool(injected) and bool(failed)
    measured = (f"units {len(runs)}; not as the rule: {wrong}; failed and then done {failed}; "
                f"injected {[record['unit'] for record in injected]}; rows 'skipped' "
                f"{skipped}")  # fmt: skip
    return Outcome(passed, measured)


def step_table_rows(path: Path) -> list[dict[str, str]]:
    """The rows of one of stage 2-5's step tables; empty if the table does not exist.

    The tables are written by frozen_candidates.week and preranking.week (the torch side, so
    their column lists are not imported here), and their headers hold many more columns than
    the two this check reads. read_rows wants the whole header, so these two tables are read
    by the columns the check needs (the T4 comparison of v2-s6-m1 stopped on read_rows).

    Raises:
        ValueError: If the table lacks run_id or step.
    """
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        missing = [column for column in STEP_TABLE_COLUMNS if column not in header]
        if missing:
            raise ValueError(f"{path} has columns {header}, without {missing}")
        return list(reader)


def step_outcome(work_root: Path, week: str) -> Outcome:
    """o5-shard's steps: each recorded once in its table (a finished step was never redone)."""
    counts: dict[str, int] = {}
    run_ids: set[str] = set()
    for table in STEP_TABLES:
        for row in step_table_rows(work_root / "results" / f"{table}_{week}.csv"):
            counts[f"{table}:{row['step']}"] = counts.get(f"{table}:{row['step']}", 0) + 1
            run_ids.add(row["run_id"])
    twice = sorted(step for step, count in counts.items() if count != 1)
    measured = (f"steps {len(counts)}, each recorded once: {not twice} {twice}; their runs "
                f"{sorted(run_ids)}")  # fmt: skip
    return Outcome(not twice and bool(counts), measured)


def structure_rows(state: PipelineState, tick: Attempt, week: str) -> list[dict[str, str]]:
    """Row 6: the tick's structure, from the pipeline state's records."""
    anchor = tick.anchor.isoformat()
    rows = [row for row in task_rows(state.results)
            if row["anchor"] == anchor and row["attempt"] == str(tick.attempt)]  # fmt: skip
    failed_dir = state.attempt_dir(tick.anchor, tick.attempt) / ".failed"
    records = [read_json(path) for path in sorted(failed_dir.glob("*.json"))]
    injected = [record for record in records if record.get("injected")]
    rule = ("every task ran once; a rerun after an injected failure resumed without computing a "
            "finished task again")  # fmt: skip
    where = f"{state.root.name} weeks/{anchor}/a{tick.attempt}"
    return [
        acceptance_row("t4", "6", (f"{where}: results/tasks/, .failed/", "the design"), rule,
                       structure_outcome(rows, injected)),
        acceptance_row("t4", "6", (f"{tick.work_root.name}: o5-shard's step tables",
                                   "the design"), rule, step_outcome(tick.work_root, week)),
    ]  # fmt: skip


# ---------------------------------------------------------------- part close


def values_of(path: Path, week: str) -> dict[tuple[str, str, str], dict[str, str]]:
    """The rows of a values table for one week, by (kind, name, slice)."""
    return {(row["kind"], row["name"], row["slice"]): row
            for row in read_rows(path, VALUE_COLUMNS) if row["week"] == week}  # fmt: skip


def sum_outcome(mine: Mapping[str, str], theirs: Mapping[str, str], tolerance: float) -> Outcome:
    """An AP@12 sum (or a stage sum) against the record: the same count, total within tolerance."""
    gap = relative_difference(float(mine["total"]), float(theirs["total"]))
    same_count = float(mine["count"]) == float(theirs["count"])
    measured = (f"total {mine['total']} against {theirs['total']}, relative difference "
                f"{gap!r}; count {mine['count']} against {theirs['count']}")  # fmt: skip
    return Outcome(same_count and gap <= tolerance, measured)


def sum_rows(
    state: PipelineState, acceptance: AcceptanceSettings, close: Attempt
) -> list[dict[str, str]]:
    """Rows 2 and 3: c2-evaluate's sums of the closed week against stage 5's evaluation."""
    week = acceptance.closed_week
    mine = values_of(close.work_root / "results" / acceptance.values_table, week)
    evaluation = record_root(state, acceptance, "t4_evaluation") / acceptance.evaluation_table
    theirs = values_of(evaluation, week)
    against = f"{acceptance.records['t4_evaluation']}/{acceptance.evaluation_table}"
    groups = (("2", acceptance.gpu_orders, acceptance.gpu_tolerance, ("order",)),
              ("3", acceptance.other_orders, acceptance.other_tolerance, ("order",)),
              ("3", (), acceptance.other_tolerance, acceptance.stage_kinds))  # fmt: skip
    rows = []
    for number, names, tolerance, kinds in groups:
        keys = [key for key in mine if key[0] in kinds and (not names or key[1] in names)]
        if not keys:
            raise ValueError(f"c2-evaluate wrote no row of {kinds} {names} for {week}")
        for key in sorted(keys):
            rule = f"within {tolerance:g} relative"
            outcome = sum_outcome(mine[key], theirs[key], tolerance) if key in theirs else Outcome(
                False, "no such row in the record")  # fmt: skip
            rows.append(acceptance_row("close", number, (":".join(key), against), rule, outcome))
    return rows


def read_folder(folder: Path, columns: list[str] | None = None) -> pl.DataFrame:
    """Every part of a committed folder, checked against its record, in the parts' order."""
    parts = part_files(verified_folder(folder))
    return pl.concat([pl.read_parquet(path, columns=columns) for path in parts])


def dcn_report(mine: pl.DataFrame, theirs: pl.DataFrame) -> str:
    """C's scores against m0's: the keys, the largest difference, the share above 1e-5."""
    if not mine.select(KEYS).equals(theirs.select(KEYS)):
        return "the scored keys differ"
    gaps = np.abs(mine["score"].to_numpy().astype(np.float64) - theirs["score"].to_numpy())
    return (f"keys equal; largest score difference {float(gaps.max())!r}; share of rows above "
            f"1e-5: {float((gaps > 1e-5).mean())!r}")  # fmt: skip


def overlap_report(mine: pl.DataFrame, theirs: pl.DataFrame) -> str:
    """The blend's Top-12 against m0's: identical ordered lists, and the mean overlap of 12."""
    identical = ordered_lists_share(mine, theirs, "rank")
    joined = mine.select(KEYS).join(theirs.select(KEYS), on=list(KEYS), how="inner")
    queries = mine["query_id"].n_unique()
    return (f"identical ordered Top-12 {identical!r} of {queries} queries; mean overlap "
            f"{joined.height / max(queries, 1) / 12!r} of 12")  # fmt: skip


def reported_rows(
    state: PipelineState, acceptance: AcceptanceSettings, tick: Attempt
) -> list[dict[str, str]]:
    """Row 2's reported values: C retrained on the T4 and the blend's Top-12, against m0's."""
    theirs_root = record_root(state, acceptance, "t4_week")
    scores, top12 = acceptance.reported["dcn_scores"], acceptance.reported["blend_top12"]
    dcn = dcn_report(read_folder(tick.work_root / scores), read_folder(theirs_root / scores))
    blend = overlap_report(read_folder(tick.work_root / top12), read_folder(theirs_root / top12))
    week = acceptance.records["t4_week"]
    return [
        acceptance_row("close", "2", (scores, f"{week}/{scores}"), "reported", dcn),
        acceptance_row("close", "2", (top12, f"{week}/{top12}"), "reported", blend),
    ]


def sample_rows(
    state: PipelineState, acceptance: AcceptanceSettings, close: Attempt
) -> list[dict[str, str]]:
    """Row 4: c3-samples' samples of the closed week against v2-s5-m2's, exact."""
    theirs_root = record_root(state, acceptance, "t4_samples")
    rows = []
    for folder in acceptance.samples:
        outcome = compare_folders(close.work_root / folder, theirs_root / folder,
                                  acceptance.float_columns, acceptance.float_tolerance)  # fmt: skip
        against = f"{acceptance.records['t4_samples']}/{folder}"
        rows.append(acceptance_row("close", "4", (folder, against), "exact", outcome))
    return rows


# ---------------------------------------------------------------- the parts and their table


def rehearsal_anchors(settings: TickSettings, state: PipelineState) -> tuple[date, date]:
    """(the open tick's anchor, the close-only tick's anchor) of the rehearsal state.

    Raises:
        ValueError: If the state has not exactly one of each (m1's rehearsal has).
    """
    name = state.root.name
    anchors = settings.anchors_of(name)
    opened = [anchor for anchor in anchors if not settings.is_close_only(name, anchor)]
    closing = [anchor for anchor in anchors if settings.is_close_only(name, anchor)]
    if len(opened) != 1 or len(closing) != 1:
        raise ValueError(f"{name}: the comparisons need one open and one close-only tick")
    return opened[0], closing[0]


def plain_part_rows(
    part: str, settings: TickSettings, state: PipelineState, acceptance: AcceptanceSettings
) -> list[dict[str, str]]:
    """The rows of the part t4 or close (see the module docstring).

    Raises:
        ValueError: For another part.
    """
    opened, closing = rehearsal_anchors(settings, state)
    tick = closed_attempt(settings, state, opened)
    if part == "t4":
        week = settings.week_at(opened).name
        return t4_rows(state, acceptance, tick) + structure_rows(state, tick, week)
    if part == "close":
        close = closed_attempt(settings, state, closing)
        return (sum_rows(state, acceptance, close) + reported_rows(state, acceptance, tick)
                + sample_rows(state, acceptance, close))  # fmt: skip
    raise ValueError(f"the plain parts are t4 and close, not {part!r}")


def acceptance_file(state: PipelineState, part: str) -> Path:
    """{pipeline state}/results/acceptance_<part>.csv."""
    if part not in PARTS:
        raise ValueError(f"the parts are {PARTS}, not {part!r}")
    return state.results / f"acceptance_{part}.csv"


def write_acceptance(state: PipelineState, part: str, rows: Sequence[Mapping[str, str]]) -> int:
    """Write the part's table once (all rows in one write); the number of rows that failed.

    Raises:
        FileExistsError: If the part's table exists: a comparison is made once.
    """
    path = acceptance_file(state, part)
    now = utc_now()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(ACCEPTANCE_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "written_at_utc": now})
    return sum(1 for row in rows if row["passed"] == NO)
