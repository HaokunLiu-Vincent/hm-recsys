"""The report of v2-s4-m3, from committed or downloaded tables (docs/proposal.md §5.13).

On the laptop; it reads no label and writes nothing. scripts/v2_rank_final_status.py prints it.

    curves     a LightGBM run's pooled and weekly MAP@12 at every reading point (m1's sums tables)
    diagnostic each diagnostic run against S2-f1 (m1's record, seed 42) at equal reading points
               and at the curves' maxima, per week (Table 62's form)
    seeds      S2-f1's three seeds at 600 trees and their spread
    overlaps   an order's mean number of Top-12 articles shared with S2-f1 at 600 trees a query,
               and the share of queries with the same twelve (final_overlap_arms)

This module imports neither torch nor lightgbm.
"""

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.preranking.search_rule import Value

TARGETS = ("V1", "V2", "V3", "V4")


def read_csv(path: Path) -> list[dict[str, str]]:
    """The rows of a CSV table."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def curve(rows: Sequence[Mapping[str, str]], run: str, slice_name: str = "all") -> dict[int, Value]:
    """Point -> the run's pooled and weekly MAP@12 (sums rows of every target).

    Raises:
        ValueError: If a point lacks a target.
    """
    found: dict[int, dict[str, tuple[int, float]]] = {}
    for row in rows:
        if row["run"] == run and row["slice"] == slice_name:
            pair = (int(row["queries"]), float(row["ap_sum"]))
            found.setdefault(int(row["point"]), {})[row["target"]] = pair
    out = {}
    for point, by_target in sorted(found.items()):
        if set(by_target) != set(TARGETS):
            raise ValueError(f"{run} at {point}: targets {sorted(by_target)}")
        pairs = [by_target[target] for target in TARGETS]
        weeks = tuple(total / queries for queries, total in pairs)
        out[point] = Value(run, sum(p[1] for p in pairs) / sum(p[0] for p in pairs), weeks)
    return out


@dataclass(frozen=True)
class Comparison:
    """A run against S2-f1 at one reading (relative differences, derived)."""

    point: str
    run_value: Value
    reference_value: Value

    @property
    def pooled(self) -> float:
        """The relative difference of the pooled values."""
        return self.run_value.pooled / self.reference_value.pooled - 1

    @property
    def weeks(self) -> tuple[float, ...]:
        """The relative differences of the weeks."""
        return tuple(a / b - 1 for a, b in zip(self.run_value.weeks, self.reference_value.weeks,
                                               strict=True))  # fmt: skip


def diagnostic(run_curve: Mapping[int, Value], reference: Mapping[int, Value]) -> list[Comparison]:
    """The run against S2-f1 at every shared reading point, then at the two curves' maxima."""
    out = [Comparison(str(point), run_curve[point], reference[point])
           for point in sorted(run_curve) if point in reference]  # fmt: skip
    best_run = max(run_curve, key=lambda point: run_curve[point].pooled)
    best_ref = max(reference, key=lambda point: reference[point].pooled)
    out.append(Comparison(f"maxima ({best_run} / {best_ref})", run_curve[best_run],
                          reference[best_ref]))  # fmt: skip
    return out


def seed_spread(values: Sequence[Value]) -> tuple[float, float]:
    """(the largest minus the smallest pooled value, that over the first's)."""
    pooled = [value.pooled for value in values]
    spread = max(pooled) - min(pooled)
    return spread, spread / pooled[0]


def overlap_means(rows: Sequence[Mapping[str, str]]) -> dict[str, tuple[float, float]]:
    """Order -> (the mean shared Top-12 articles a query, the share of identical lists)."""
    totals: dict[str, list[int]] = {}
    for row in rows:
        entry = totals.setdefault(row["order"], [0, 0, 0])
        entry[0] += int(row["queries"])
        entry[1] += int(row["overlap_sum"])
        entry[2] += int(row["identical_queries"])
    return {order: (shared / queries, identical / queries)
            for order, (queries, shared, identical) in totals.items()}  # fmt: skip


def comparison_lines(comparisons: Sequence[Comparison]) -> list[str]:
    """Markdown lines of comparisons: the reading, the two pooled values, the differences."""
    lines = [
        "| Reading | Run | S2-f1 | Pooled | V1 | V2 | V3 | V4 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in comparisons:
        weeks = " | ".join(f"{100 * week:+.2f}%" for week in item.weeks)
        values = f"{item.run_value.pooled:.6f} | {item.reference_value.pooled:.6f}"
        lines.append(f"| {item.point} | {values} | {100 * item.pooled:+.2f}% | {weeks} |")
    return lines
