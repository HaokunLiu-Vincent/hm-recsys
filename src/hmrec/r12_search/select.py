"""The values of the search of R12, pooled from the week tables (v2-s2-m2).

docs/proposal.md §5.5. The statistic is v2-s2-m0's (hmrec.recall_search.select): the union
recall R12 adds to the base of the user's decision 2 (R1-R5 at the reference quotas and
v2's R6 at 500), averaged over the ladder 50..400, pooled by query over the weeks. Each
week job stores one week's sums per (source, option, epoch) (r12_measures_{fold}.csv);
any set of weeks is pooled from them without reading a label again. The rules (margin,
best epoch, choose) are those of the search of R6 (hmrec.r6_search.select), by import.

Next to the statistic, the share of R12's hits that v2's R6 also returns:

    r6_share = sum over the weeks of hits_at_max_in_r6 / sum of hits_at_max

(pooled over the labels: the labels R12 holds within 400 that v2's R6 holds within 500).

This module imports neither polars, torch nor lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hmrec.csv_records import read_rows
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import part_table_file
from hmrec.r6_search.select import row_sums
from hmrec.r12_search.records import MEASURE_COLUMNS, MEASURE_TABLE
from hmrec.recall_search.select import ConfigurationValues, merge_sums, values_from_sums
from hmrec.recall_v2.sequential.settings import R12_CHANNEL

R12 = R12_CHANNEL
MeasureKey = tuple[str, str, str, int]  # (fold, source, option, epoch)


@dataclass(frozen=True)
class R12Values:
    """The pooled values of one model (or chain) over some weeks.

    Attributes:
        values: The statistic, its weekly values, R12 alone per quota, the slices, rows.
        hits: Labels it holds within the ladder's maximum (summed over the weeks).
        hits_in_r6: Those of them v2's R6 holds within its quota.
    """

    values: ConfigurationValues
    hits: int
    hits_in_r6: int

    @property
    def r6_share(self) -> float:
        """hits_in_r6 / hits (NaN without a hit)."""
        return self.hits_in_r6 / self.hits if self.hits else math.nan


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
    parts: Sequence[MeasureKey],
    ladder_length: int,
    name: str,
) -> R12Values | None:
    """The values over several weeks, each week from its own (fold, source, option, epoch).

    Args:
        measures: From read_measures.
        parts: One key per week, in the order of the weeks.
        ladder_length: Quotas of the ladder.
        name: The name of the result (e.g. "sasrec_mm_h50@3").

    Returns:
        The pooled values, or None if a week's row is missing.
    """
    rows = [measures.get(key) for key in parts]
    present = [row for row in rows if row is not None]
    if len(present) != len(parts):
        return None
    sums = merge_sums([row_sums(row, ladder_length) for row in present])
    return R12Values(
        values_from_sums(name, R12, "r12", sums),
        sum(int(row["hits_at_max"]) for row in present),
        sum(int(row["hits_at_max_in_r6"]) for row in present),
    )


def same_source_values(
    measures: Mapping[MeasureKey, Mapping[str, str]],
    key: tuple[str, str, int],
    folds: Sequence[str],
    ladder_length: int,
) -> R12Values | None:
    """The values of one (source, option, epoch) over the weeks; None if a week is missing."""
    source, option, epoch = key
    parts = [(fold, source, option, epoch) for fold in folds]
    return pooled_values(measures, parts, ladder_length, f"{option}@{epoch}")
