"""The wide table's own pieces (hmrec.ranking.wide; v1's feature code has its own tests).

- The histories of 50 purchases (R6's function, the history of the five *_hist features)
  do not change with poison lines on and after the anchor (AGENTS.md §7), and hold every
  purchase of the example fold (it has fewer than 50 per customer).
- A panel pair missing from the pre-ranking table part is refused; the shared columns'
  check allows a float sum one float32 rounding (counted) and refuses any other difference,
  naming the column; pop_bucket_score off pop_score is refused.
- The column statistics count NaN as missing.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from feature_example import LINES, POISON, make_fold

from hmrec.ranking.settings import FloatSums
from hmrec.ranking.wide import (
    PRE,
    ColumnStats,
    check_shared,
    history_arrays,
    pop_bucket_difference,
    prerank_rows,
)


def test_the_histories_of_50_ignore_poison_lines() -> None:
    clean = history_arrays(make_fold(LINES), 50)
    poisoned = history_arrays(make_fold(LINES + POISON), 50)
    np.testing.assert_array_equal(clean.history, poisoned.history)
    np.testing.assert_array_equal(clean.history_mask, poisoned.history_mask)
    assert clean.history.shape[1] == 50 and int(clean.history_mask.sum()) > 0


def test_a_panel_pair_missing_from_the_table_is_refused(tmp_path: Path) -> None:
    keys = {"query_id": pl.Int32, "article_idx": pl.Int32}
    table = pl.DataFrame({"query_id": [1, 1], "article_idx": [5, 6], "depth": [800, 800],
                          "tt_dot": [0.5, 0.25], "r7_rank": [1.0, float("nan")]},
                         schema_overrides=keys)  # fmt: skip
    path = tmp_path / "part-00000.parquet"
    table.write_parquet(path)
    panel = pl.DataFrame({"query_id": [1], "article_idx": [6]}, schema=keys)
    rows = prerank_rows(path, panel, (("r7_rank",), ("tt_dot",)))
    assert rows.columns == ["query_id", "article_idx", "r7_rank", f"{PRE}tt_dot"]
    with pytest.raises(ValueError, match="not in the pre-ranking table"):
        prerank_rows(path, pl.DataFrame({"query_id": [1], "article_idx": [7]}, schema=keys),
                     (("r7_rank",), ("tt_dot",)))  # fmt: skip


SUMS = FloatSums(("ui_decay_ptype",), 1e-6)


def test_the_shared_columns_and_r1s_score_are_checked() -> None:
    rows = pl.DataFrame({"age": [30.0, float("nan")], f"{PRE}age": [30.0, float("nan")],
                         "pop_rank": [1.0, float("nan")], "pop_score": [2.0, float("nan")],
                         "pop_bucket_score": [2.0, 0.0]}).cast(pl.Float32)  # fmt: skip
    assert check_shared(rows, ("age",), SUMS, "test") == {}
    assert pop_bucket_difference(rows, 1e-5, "test") == 0.0
    # A float sum may be one float32 rounding off (counted); another column may not.
    up = float(np.nextafter(np.float32(30), np.float32(31)))
    near = rows.with_columns(pl.Series("age", [up, float("nan")], dtype=pl.Float32))
    with pytest.raises(ValueError, match="age"):
        check_shared(near, ("age",), SUMS, "test")
    decay = near.rename({"age": "ui_decay_ptype", f"{PRE}age": f"{PRE}ui_decay_ptype"})
    assert check_shared(decay, ("ui_decay_ptype",), SUMS, "test") == {"ui_decay_ptype": 1}
    far = decay.with_columns(pl.lit(31.0, dtype=pl.Float32).alias("ui_decay_ptype"))
    with pytest.raises(ValueError, match="ui_decay_ptype"):
        check_shared(far, ("ui_decay_ptype",), SUMS, "test")
    with pytest.raises(ValueError, match="pop_bucket_score"):
        off = rows.with_columns(pl.lit(2.1, dtype=pl.Float32).alias("pop_bucket_score"))
        pop_bucket_difference(off, 1e-5, "test")


def test_the_statistics_count_nan_as_missing() -> None:
    stats = ColumnStats()
    stats.add(np.array([1.0, np.nan, 3.0], dtype=np.float32))
    assert (stats.rows, stats.missing, stats.low, stats.high, stats.total) == (3, 1, 1.0, 3.0, 4.0)
