"""The check of the V path on an F week (v2-s4-m0; docs/proposal.md §5.10, item 2).

The V path is first run on F4 (into stage 4's state): its table must equal stage 3's F4 table
restricted to depth <= 800, and its samples the rows the lock reads from stage 3's F4 samples
(40 negatives per positive, depth <= 800), part by part:

    rows      the same pairs, in the same order (any difference fails the check)
    columns   every value equal, NaN equal to NaN, except two kinds of column, which may differ
              by at most their tolerance, |mine - theirs| / max(1, |theirs|) (a NaN on one side
              only is an infinite difference):
                  the columns whose sources the check computes again (seq_dot from R12's
                  vectors, icf_pair_score from R4's source): m0's dot tolerance, 1e-5
                  the float sums (configs/v2/ranking.yaml: float_sums; float64 sums or means of
                  a multi-threaded group_by, whose order is not fixed): one float32 rounding,
                  1e-6
              Integer, count and category columns are compared exactly. For every column the
              number of values that are not bit-equal is reported.

Any difference beyond these stops v2-s4-m0 before the V weeks' jobs; it is reported, and
nothing is changed to make it pass (the user's instruction of 2026-12-08).

This module imports neither torch nor lightgbm, and reads no label.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from hmrec.preranking.columns import ARTICLE_IDX, QUERY_ID

CHECK_COLUMNS = (
    "week", "output", "column", "rows", "not_bit_equal", "largest_relative_difference",
    "allowed", "passed",
)  # fmt: skip


@dataclass
class ColumnCheck:
    """One column of one output, summed over the parts."""

    rows: int = 0
    not_bit_equal: int = 0
    largest: float = 0.0

    def add(self, mine: np.ndarray, theirs: np.ndarray) -> None:
        """Add one part's values of the column (aligned arrays of one dtype)."""
        self.rows += mine.size
        if np.issubdtype(mine.dtype, np.floating):
            mine64, theirs64 = mine.astype(np.float64), theirs.astype(np.float64)
            both_nan = np.isnan(mine64) & np.isnan(theirs64)
            equal = (mine64 == theirs64) | both_nan
            difference = np.abs(mine64 - theirs64) / np.maximum(1.0, np.abs(theirs64))
            difference = np.where(both_nan, 0.0, np.where(np.isnan(difference), np.inf, difference))
        else:
            equal = mine == theirs
            difference = np.where(equal, 0.0, np.inf)
        self.not_bit_equal += int(np.count_nonzero(~equal))
        if difference.size:
            self.largest = max(self.largest, float(difference.max()))


def add_part(
    checks: dict[str, ColumnCheck], mine: pl.DataFrame, theirs: pl.DataFrame, label: str
) -> None:
    """Compare one part of an output with stage 3's, column by column.

    Raises:
        ValueError: If the columns, their dtypes, the rows or their order differ.
    """
    if mine.schema != theirs.schema:
        raise ValueError(f"{label}: the columns differ from stage 3's")
    keys = [QUERY_ID, ARTICLE_IDX]
    if mine.height != theirs.height or not mine.select(keys).equals(theirs.select(keys)):
        raise ValueError(f"{label}: {mine.height} rows against stage 3's {theirs.height}, or "
                         "another order of the pairs")  # fmt: skip
    for name in mine.columns:
        checks.setdefault(name, ColumnCheck()).add(mine[name].to_numpy(), theirs[name].to_numpy())


def allowances(loose: Sequence[tuple[Sequence[str], float]]) -> dict[str, float]:
    """Column -> the relative difference it may have, from (columns, tolerance) groups."""
    allowed: dict[str, float] = {}
    for columns, tolerance in loose:
        for name in columns:
            allowed[name] = max(allowed.get(name, 0.0), tolerance)
    return allowed


def check_rows(
    week: str, output: str, checks: dict[str, ColumnCheck], allowances_of: Mapping[str, float]
) -> list[dict[str, str]]:
    """The rows of check_{week}.csv of one output (see the module docstring).

    Args:
        week: The F week.
        output: "table" or "samples".
        checks: Column -> its check over every part.
        allowances_of: Column -> the relative difference it may have (0 if not named).
    """
    rows = []
    for name, check in checks.items():
        allowed = allowances_of.get(name, 0.0)
        passed = check.largest <= allowed
        rows.append({
            "week": week, "output": output, "column": name, "rows": str(check.rows),
            "not_bit_equal": str(check.not_bit_equal),
            "largest_relative_difference": repr(check.largest), "allowed": repr(allowed),
            "passed": str(passed),
        })  # fmt: skip
    return rows


def failed(rows: Sequence[dict[str, str]]) -> list[str]:
    """The (output, column) of every failed row."""
    return [f"{row['output']}.{row['column']}" for row in rows if row["passed"] != "True"]
