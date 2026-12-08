"""The gate report of phase A, from the downloaded tables (v2-s4-m2; docs/proposal.md §5.12).

On the laptop, from m2's tables (hmrec.ranking.dcn_records), m1's committed tables
(results/v2_s4_m1/) and m0's baselines (results/v2_s4_m0/baselines_labels.csv). It reads no label
and writes nothing; scripts/v2_rank_dcn_status.py prints its tables. For each seed and pooled over
V1-V4, with the four weeks and the two slices:

    epochs       MAP@12 after each epoch, and the seed spread after the last
                 (the largest minus the smallest pooled value; relative to seed 42's)
    comparisons  S2-f1 at the rule's 400 trees and at 600, m1's reference, v1 on the v2 runtime,
                 the pre-ranker's order, with the differences per week
    cost         the cost per week of training and scoring one model, next to S2-f1's
    blend        the preliminary blend per seed, its difference from the better single arm per
                 week, and the Top-12 overlap of the two arms

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.csv_records import read_rows
from hmrec.preranking.search_rule import Value
from hmrec.ranking.baselines import BASELINE_COLUMNS
from hmrec.ranking.dcn_records import (
    ALL,
    DcnBook,
    blend_run_name,
    lgb_run_name,
    ref_run_name,
)
from hmrec.ranking.dcn_settings import DcnSettings
from hmrec.ranking.search_records import Book

PRERANK, V1_RECORD = "prerank", "v1_record_v2_runtime"
M1_REFERENCE = ("S0-seed42", 500)


@dataclass(frozen=True)
class Row:
    """One line of a report table: a name, its pooled and weekly values, its slices."""

    name: str
    pooled: float
    weeks: tuple[float, ...]
    slices: tuple[float | None, ...]


def row_of(name: str, value: Value, slices: Sequence[Value | None]) -> Row:
    """A report line from a value and its slices' values."""
    return Row(name, value.pooled, tuple(value.weeks),
               tuple(None if item is None else item.pooled for item in slices))  # fmt: skip


def dcn_rows(book: DcnBook, settings: DcnSettings, slices: Sequence[str]) -> list[Row]:
    """Every seed's MAP@12 after each epoch (the ref parts)."""
    targets = tuple(part.targets[0] for part in settings.ref_parts())
    rows = []
    for seed in settings.training.seeds:
        run = ref_run_name(seed)
        for epoch in range(1, settings.training.epochs + 1):
            value = book.value(run, targets, epoch)
            extra = [book.value(run, targets, epoch, name) for name in slices]
            rows.append(row_of(f"DCNv2 seed {seed}, epoch {epoch}", value, extra))
    return rows


def seed_spread(book: DcnBook, settings: DcnSettings) -> tuple[float, float]:
    """(largest - smallest pooled value after the last epoch, that / seed 42's value)."""
    targets = tuple(part.targets[0] for part in settings.ref_parts())
    last = settings.training.epochs
    values = {seed: book.value(ref_run_name(seed), targets, last).pooled
              for seed in settings.training.seeds}  # fmt: skip
    spread = max(values.values()) - min(values.values())
    first = values[settings.training.seeds[0]]
    return spread, spread / first


def baseline_value(path: Path, order: str, targets: Sequence[str], name: str = ALL) -> Value | None:
    """m0's recorded MAP@12 of an order (prerank or v1's record), weekly and pooled."""
    rows = {row["week"]: row for row in read_rows(path, BASELINE_COLUMNS)
            if row["order"] == order and row["slice"] == name}  # fmt: skip
    if not all(target in rows for target in targets):
        return None
    pooled_key = "+".join(targets)
    weeks = tuple(float(rows[target]["map_at_k"]) for target in targets)
    if pooled_key in rows:
        pooled = float(rows[pooled_key]["map_at_k"])
    else:
        queries = [float(rows[target]["queries"]) for target in targets]
        pooled = sum(w * q for w, q in zip(weeks, queries, strict=True)) / sum(queries)
    return Value(order, pooled, weeks)


def m1_value(book: Book, run: str, targets: Sequence[str], point: int, name: str = ALL) -> Value:
    """m1's recorded value of a run at a point (pooled by query)."""
    pairs = [book.sums[(run, target, point, name)] for target in targets]
    weeks = tuple(total / queries for queries, total in pairs)
    pooled = sum(pair[1] for pair in pairs) / sum(pair[0] for pair in pairs)
    return Value(run, pooled, weeks)


def comparison_rows(
    books: tuple[DcnBook, Book], settings: DcnSettings, slices: Sequence[str], baselines: Path
) -> list[Row]:
    """The arms next to DCNv2: S2-f1 at 400 and 600, m1's reference, v1, the pre-ranker."""
    book, m1 = books
    targets = tuple(settings.parts["lgb600"].targets)
    arm = settings.lightgbm_arm
    lgb600 = lgb_run_name(arm.run, arm.trees)
    rows = [
        row_of(f"S2-f1 at {arm.rule_trees} trees (m1's rule)",
               m1_value(m1, arm.run, targets, arm.rule_trees),
               [m1_value(m1, arm.run, targets, arm.rule_trees, name) for name in slices]),
        row_of(f"S2-f1 at {arm.trees} trees (lgb600)", book.value(lgb600, targets, arm.trees),
               [book.value(lgb600, targets, arm.trees, name) for name in slices]),
        row_of(f"m1's reference {M1_REFERENCE[0]} at {M1_REFERENCE[1]} trees",
               m1_value(m1, M1_REFERENCE[0], targets, M1_REFERENCE[1]),
               [m1_value(m1, M1_REFERENCE[0], targets, M1_REFERENCE[1], name) for name in slices]),
    ]  # fmt: skip
    for order, label in ((V1_RECORD, "v1 on the v2 runtime"), (PRERANK, "the pre-ranker's order")):
        value = baseline_value(baselines, order, targets)
        if value is not None:
            extra = [baseline_value(baselines, order, targets, name) for name in slices]
            rows.append(row_of(label, value, extra))
    return rows


def blend_rows(
    book: DcnBook, settings: DcnSettings, slices: Sequence[str]
) -> list[tuple[Row, tuple[float, ...]]]:
    """Each seed's preliminary blend, with its difference from the better single arm per week."""
    targets = tuple(settings.parts["gate"].targets)
    arm = settings.lightgbm_arm
    lgb = book.value(lgb_run_name(arm.run, arm.trees), targets, arm.trees)
    rows = []
    for seed in settings.training.seeds:
        blend = book.value(blend_run_name(seed), targets, 0)
        dcn = book.value(ref_run_name(seed), targets, settings.training.epochs)
        better = tuple(max(a, b) for a, b in zip(lgb.weeks, dcn.weeks, strict=True))
        differences = tuple(x - y for x, y in zip(blend.weeks, better, strict=True))
        extra = [book.value(blend_run_name(seed), targets, 0, name) for name in slices]
        rows.append((row_of(f"blend with DCNv2 seed {seed}", blend, extra), differences))
    return rows


def overlap_means(book: DcnBook, settings: DcnSettings) -> dict[int, tuple[float, float]]:
    """Seed -> (the mean number of shared Top-12 articles a query, the share of identical lists)."""
    out = {}
    for seed in settings.training.seeds:
        entries = [book.overlap[(seed, target)] for target in settings.parts["gate"].targets]
        queries = sum(entry[0] for entry in entries)
        out[seed] = (sum(entry[1] for entry in entries) / queries,
                     sum(entry[2] for entry in entries) / queries)  # fmt: skip
    return out


def cost_per_week(book: DcnBook, run: str, targets: Sequence[str], epoch: int) -> float:
    """The mean over the targets of one model's computed cost up to the epoch (USD)."""
    costs = [float(book.timing[(run, target, epoch)]["cost_usd"]) for target in targets]
    return sum(costs) / len(costs)


def markdown(rows: Sequence[Row], slices: Sequence[str], targets: Sequence[str]) -> str:
    """A markdown table of report lines."""
    header = ["", "Pooled", *targets, *slices]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        extra = ["" if value is None else f"{value:.6f}" for value in row.slices]
        cells = [row.name, f"{row.pooled:.6f}", *(f"{w:.6f}" for w in row.weeks), *extra]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def differences(rows: Sequence[Row], against: Row) -> Mapping[str, tuple[float, ...]]:
    """Each row's relative difference from `against`, pooled then per week."""
    out = {}
    for row in rows:
        pooled = row.pooled / against.pooled - 1
        weeks = tuple(a / b - 1 for a, b in zip(row.weeks, against.weeks, strict=True))
        out[row.name] = (pooled, *weeks)
    return out
