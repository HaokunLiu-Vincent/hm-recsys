"""The check of the V path (hmrec.ranking.check), by hand.

Two parts compared column by column: equal values (NaN equal to NaN) pass with 0 not
bit-equal; a recomputed column (seq_dot, 1e-5) within its tolerance passes and counts its not
bit-equal values; a float sum (ui_decay_ptype, 1e-6) one float32 rounding off passes and is
counted, a hundred roundings off fails; another column that differs, a NaN on one side, an integer
column off by one, or another order of the pairs fails.
"""

import math

import numpy as np
import polars as pl
import pytest

from hmrec.ranking.check import ColumnCheck, add_part, allowances, check_rows, failed

ALLOWED = allowances([(("seq_dot",), 1e-5), (("ui_decay_ptype",), 1e-6)])


def part(values: list[float], seq: list[float], order: list[int] | None = None) -> pl.DataFrame:
    articles = order or [1, 2, 3]
    schema = {"query_id": pl.Int32, "article_idx": pl.Int32, "tt_dot": pl.Float32,
              "seq_dot": pl.Float32}  # fmt: skip
    return pl.DataFrame({"query_id": [7, 7, 7], "article_idx": articles, "tt_dot": values,
                         "seq_dot": seq}, schema=schema)  # fmt: skip


def rows_of(mine: pl.DataFrame, theirs: pl.DataFrame) -> list[dict[str, str]]:
    checks: dict[str, ColumnCheck] = {}
    add_part(checks, mine, theirs, "test")
    return check_rows("F4", "table", checks, ALLOWED)


def test_equal_parts_pass_and_nan_equals_nan() -> None:
    nan = math.nan
    rows = rows_of(part([0.5, nan, 1.0], [1.0, 2.0, nan]), part([0.5, nan, 1.0], [1.0, 2.0, nan]))
    assert failed(rows) == []
    assert {row["column"]: row["not_bit_equal"] for row in rows}["tt_dot"] == "0"


def test_a_recomputed_column_within_its_tolerance_passes() -> None:
    rows = rows_of(
        part([0.5, 0.25, 1.0], [1.0, 2.0, 3.000001]), part([0.5, 0.25, 1.0], [1.0, 2.0, 3.0])
    )
    by_column = {row["column"]: row for row in rows}
    assert failed(rows) == [] and by_column["seq_dot"]["not_bit_equal"] == "1"


def test_another_column_that_differs_or_a_one_sided_nan_fails() -> None:
    rows = rows_of(
        part([0.5, 0.25, 1.0001], [1.0, 2.0, 3.0]), part([0.5, 0.25, 1.0], [1.0, 2.0, 3.0])
    )
    assert failed(rows) == ["table.tt_dot"]
    rows = rows_of(
        part([0.5, 0.25, 1.0], [1.0, 2.0, math.nan]), part([0.5, 0.25, 1.0], [1.0, 2.0, 3.0])
    )
    assert failed(rows) == ["table.seq_dot"]


def test_another_order_of_the_pairs_is_refused() -> None:
    with pytest.raises(ValueError, match="order"):
        rows_of(
            part([0.5, 0.25, 1.0], [1.0, 2.0, 3.0], [1, 3, 2]),
            part([0.5, 0.25, 1.0], [1.0, 2.0, 3.0]),
        )


DECAY_SCHEMA = {"query_id": pl.Int32, "article_idx": pl.Int32, "ui_decay_ptype": pl.Float32,
                "product_type_no": pl.Int16}  # fmt: skip


def decay_part(value: float, codes: int) -> pl.DataFrame:
    return pl.DataFrame({"query_id": [7], "article_idx": [1], "ui_decay_ptype": [value],
                         "product_type_no": [codes]}, schema=DECAY_SCHEMA)  # fmt: skip


def test_a_float_sum_may_be_one_rounding_off_and_a_code_never() -> None:
    base = np.float32(3.25)
    one = float(np.nextafter(base, np.float32(4)))
    # One float32 step at 3.25 is 7.3e-8 relative; a hundred steps are above 1e-6.
    far = float(base + np.float32(100) * (np.float32(one) - base))
    rows = rows_of(decay_part(one, 2), decay_part(float(base), 2))
    by_column = {row["column"]: row for row in rows}
    assert failed(rows) == [] and by_column["ui_decay_ptype"]["not_bit_equal"] == "1"
    assert failed(rows_of(decay_part(far, 2), decay_part(float(base), 2))) == [
        "table.ui_decay_ptype"
    ]
    assert failed(rows_of(decay_part(float(base), 3), decay_part(float(base), 2))) == [
        "table.product_type_no"
    ]
