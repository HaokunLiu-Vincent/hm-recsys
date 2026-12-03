"""The values and the rules of the search of R6 (v2-s2-m1; docs/proposal.md §5.4).

The statistic is that of R6's pools in v2-s2-m0 (hmrec.recall_search.select): the union
recall R6 adds to the other five v1 channels at the reference quotas, averaged over the
ladder 50..700, pooled by query over the weeks. Each week job stores one week's sums per
(source, option, epoch) (r6_measures_{fold}.csv); any set of weeks is pooled from them
without reading a label again.

The rules (configs/v2/r6_search.yaml, committed before the first run):

    margin            the largest absolute difference of the statistic between the
                      reference and its margin seeds (part B: the baseline at the reference
                      epoch; part C: the default update)
    qualifies (B)     an option, at its best epoch (the highest statistic; a tie: the
                      earlier epoch), is higher than the baseline at the reference epoch by
                      MORE than the margin, and higher in at least qualify_min_weeks weeks
    chooses (B, C, D) the highest candidate replaces the reference only if it is higher by
                      more than the margin, by at least min_relative (relative, pooled), and
                      in at least min_weeks weeks; otherwise the reference stays

This module imports neither polars, torch nor lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.csv_records import read_rows
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import MEASURE_COLUMNS, MEASURE_TABLE, part_table_file
from hmrec.r6_search.settings import ChooseRule
from hmrec.recall_search.select import (
    ConfigurationValues,
    Sums,
    empty_sums,
    merge_sums,
    values_from_sums,
)

R6 = "r6_twotower"
NO_EPOCH = 0  # the epoch field of an update chain or v1's R6 file


# ---------------------------------------------------------------- one week's sums as text


def floats_text(values: Sequence[float]) -> str:
    """Floats as text, every digit kept (repr), separated by spaces."""
    return " ".join(repr(float(value)) for value in values)


def text_floats(text: str) -> list[float]:
    """The inverse of floats_text."""
    return [float(part) for part in text.split()]


def sums_fields(sums: Sums) -> dict[str, str]:
    """One week's sums as the fields of a measure row.

    Raises:
        ValueError: If the sums hold more or fewer than one week.
    """
    if len(sums.weekly) != 1:
        raise ValueError(f"a measure row holds one week, got {len(sums.weekly)}")
    return {
        "queries": str(sums.queries),
        "statistic": repr(sums.weekly[0]),
        "v_sum": repr(sums.v_sum[0]),
        "alone": floats_text([part[0] for part in sums.alone]),
        "added": floats_text([part[0] for part in sums.added]),
        "new_hits": floats_text([part[0] for part in sums.new_hits]),
        "new_labels": str(sums.new_labels),
        "no_history_sum": repr(sums.no_history_sum[0]),
        "no_history_queries": str(sums.no_history_queries),
        "rows": repr(sums.rows[0]),
        "unique": repr(sums.unique[0]),
    }


def row_sums(row: Mapping[str, str], ladder_length: int) -> Sums:
    """The one-week sums of a measure row.

    Raises:
        ValueError: If a list does not have one value per quota of the ladder.
    """
    alone, added, new_hits = (text_floats(row[key]) for key in ("alone", "added", "new_hits"))
    if not len(alone) == len(added) == len(new_hits) == ladder_length:
        raise ValueError(f"row of {row['option']} {row['fold']}: not {ladder_length} quotas")
    sums = empty_sums(ladder_length)
    sums.weekly.append(float(row["statistic"]))
    sums.v_sum.append(float(row["v_sum"]))
    sums.queries = int(row["queries"])
    for column in range(ladder_length):
        sums.alone[column].append(alone[column])
        sums.added[column].append(added[column])
        sums.new_hits[column].append(new_hits[column])
    sums.new_labels = int(row["new_labels"])
    sums.no_history_sum.append(float(row["no_history_sum"]))
    sums.no_history_queries = int(row["no_history_queries"])
    sums.rows.append(float(row["rows"]))
    sums.unique.append(float(row["unique"]))
    return sums


# ---------------------------------------------------------------- pooling


MeasureKey = tuple[str, str, str, int]  # (fold, source, option, epoch)


def read_measures(
    paths: RecallDiagnosisPaths, folds: Sequence[str]
) -> dict[MeasureKey, dict[str, str]]:
    """Every measure row of the weeks, by (fold, source, option, epoch).

    Raises:
        ValueError: If a key appears twice (a week job measures each key once).
    """
    found: dict[MeasureKey, dict[str, str]] = {}
    for fold in folds:
        for row in read_rows(part_table_file(paths, MEASURE_TABLE, fold), MEASURE_COLUMNS):
            key = (row["fold"], row["source"], row["option"], int(row["epoch"]))
            if key in found:
                raise ValueError(f"measure {key} appears twice")
            found[key] = row
    return found


def pooled_values(
    measures: Mapping[MeasureKey, Mapping[str, str]],
    parts: Sequence[tuple[str, str, str, int]],
    ladder_length: int,
    name: str,
) -> ConfigurationValues | None:
    """The values over several weeks, each week from its own (fold, source, option, epoch).

    Args:
        measures: From read_measures.
        parts: One key per week, in the order of the weeks.
        ladder_length: Quotas of the ladder.
        name: The name of the result (e.g. "history_50@3").

    Returns:
        The pooled values, or None if a week's row is missing.
    """
    sums = []
    for key in parts:
        row = measures.get(key)
        if row is None:
            return None
        sums.append(row_sums(row, ladder_length))
    return values_from_sums(name, R6, "r6", merge_sums(sums))


def same_source_values(
    measures: Mapping[MeasureKey, Mapping[str, str]],
    source: str,
    option: str,
    epoch: int,
    folds: Sequence[str],
    ladder_length: int,
) -> ConfigurationValues | None:
    """The values of one (source, option, epoch) over the weeks; None if a week is missing."""
    parts = [(fold, source, option, epoch) for fold in folds]
    return pooled_values(measures, parts, ladder_length, f"{option}@{epoch}")


# ---------------------------------------------------------------- the rules


@dataclass(frozen=True)
class Comparison:
    """A candidate against the reference.

    Attributes:
        statistic, reference: The two pooled statistics.
        difference: statistic - reference.
        relative: difference / reference (NaN for a reference of 0).
        weeks_higher: Weeks in which the candidate's statistic is strictly higher.
        passes: Whether the rule (or the qualification) holds.
    """

    statistic: float
    reference: float
    difference: float
    relative: float
    weeks_higher: int
    passes: bool


def margin_of(statistics: Sequence[float]) -> float:
    """The largest absolute difference between any two of the statistics."""
    return max(statistics) - min(statistics)


def weeks_higher(candidate: ConfigurationValues, reference: ConfigurationValues) -> int:
    """Weeks in which the candidate is strictly higher than the reference."""
    return sum(c > r for c, r in zip(candidate.weekly, reference.weekly, strict=True))


def compare(
    candidate: ConfigurationValues,
    reference: ConfigurationValues,
    margin: float,
    min_relative: float,
    min_weeks: int,
) -> Comparison:
    """The candidate against the reference: > margin, >= min_relative and >= min_weeks."""
    difference = candidate.pooled - reference.pooled
    relative = difference / reference.pooled if reference.pooled else math.nan
    weeks = weeks_higher(candidate, reference)
    passes = difference > margin and relative >= min_relative and weeks >= min_weeks
    return Comparison(candidate.pooled, reference.pooled, difference, relative, weeks, passes)


def best_epoch(values_by_epoch: Mapping[int, ConfigurationValues]) -> int:
    """The epoch with the highest statistic; a tie goes to the earlier epoch.

    Raises:
        ValueError: If there is no epoch.
    """
    if not values_by_epoch:
        raise ValueError("no epoch to choose from")
    top = max(value.pooled for value in values_by_epoch.values())
    return min(epoch for epoch, value in values_by_epoch.items() if value.pooled == top)


def highest(candidates: Mapping[tuple[str, int], ConfigurationValues]) -> tuple[str, int]:
    """The (setting, epoch) with the highest statistic; a tie: the first in the given order.

    Raises:
        ValueError: If there is no candidate.
    """
    if not candidates:
        raise ValueError("no candidate to choose from")
    top = max(value.pooled for value in candidates.values())
    return next(key for key, value in candidates.items() if value.pooled == top)


def choose(
    candidates: Mapping[tuple[str, int], ConfigurationValues],
    reference_key: tuple[str, int],
    margin: float,
    rule: ChooseRule,
) -> tuple[tuple[str, int], tuple[str, int], Comparison]:
    """The highest candidate against the reference, by the rule.

    Args:
        candidates: (setting, epoch) -> values; the reference is one of them.
        reference_key: The reference's (setting, epoch).
        margin: The margin.
        rule: min_relative and min_weeks.

    Returns:
        (the chosen key, the highest candidate's key, its comparison with the reference).
        The chosen key is the highest if it passes, else the reference.
    """
    top = highest(candidates)
    comparison = compare(
        candidates[top], candidates[reference_key], margin, rule.min_relative, rule.min_weeks
    )
    return (top if comparison.passes else reference_key), top, comparison


def qualifies(
    values_by_epoch: Mapping[int, ConfigurationValues],
    reference: ConfigurationValues,
    margin: float,
    min_weeks: int,
) -> tuple[int, Comparison]:
    """An option's best epoch, and whether it qualifies for the combination (no relative rule)."""
    epoch = best_epoch(values_by_epoch)
    return epoch, compare(values_by_epoch[epoch], reference, margin, -math.inf, min_weeks)


def read_table(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """A table written by a stage of the selection.

    Raises:
        FileNotFoundError: If the stage has not run yet.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: run the stage that writes it first")
    return read_rows(path, columns)
