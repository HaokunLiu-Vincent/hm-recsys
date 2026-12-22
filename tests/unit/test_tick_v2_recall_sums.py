"""The strength of a score source, by hand (v2-s6-m3, part D.3; hmrec.tick_v2.recall_sums).

Three queries of a made-up week, k = 2:

    query 1   labels 10, 11   its order by seq_dot: 12, 10, 11, 13      the first two hold 10: 1/2
    query 2   label 20        its order by seq_dot: 20, 21              hold 20: 1/1
    query 3   label 30        no candidate                              0/1

So Recall@2 is (0.5 + 1 + 0) / 3 = 0.5. Query 2 has no history: its recall alone is 1. The labels 11
and 30 are new articles, and neither is in a first two: 0 of 2.
"""

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from tick_v2_example import commit

from hmrec.recall_search.measure import WeekLabels, pair_keys
from hmrec.tick_v2.recall_sums import VALUE_COLUMNS, stage_sums, strength_rows
from hmrec.union_search.parts import part_files

QUERY = np.array([1, 1, 2, 3], dtype=np.int32)
LABELS = WeekLabels(
    query_ids=np.array([1, 2, 3], dtype=np.int32),
    label_query=QUERY,
    label_keys=pair_keys(QUERY, np.array([10, 11, 20, 30], dtype=np.int32)),
    label_rows=np.array([0, 0, 1, 2], dtype=np.int64),
    new_article=np.array([False, True, False, True]),
    no_history=np.array([False, True, False]),
)
NAN = float("nan")
SCHEMA = {"query_id": pl.Int32, "article_idx": pl.Int32, "seq_dot": pl.Float32,
          "icf_pair_score": pl.Float32, "depth": pl.Int32}  # fmt: skip
ROWS = [
    [(1, 10, 0.8, 0.1, 800), (1, 11, 0.7, 0.9, 800), (1, 12, 0.9, NAN, 800),
     (1, 13, 0.1, 0.8, 1500)],
    [(2, 20, 0.5, NAN, 800), (2, 21, 0.4, NAN, 800)],
]  # fmt: skip


def table(tmp_path: Path, rows: list[list[tuple]]) -> list[Path]:
    """The parts of a committed pre-ranking table."""
    parts = {f"part-{number:05d}.parquet": pl.DataFrame(part, schema=SCHEMA, orient="row")
             for number, part in enumerate(rows)}  # fmt: skip
    folder = tmp_path / "prerank" / "W" / "table"
    folder.parent.mkdir(parents=True)
    return part_files(commit(folder, parts, {}))


def values_of(rows: list[dict[str, str]]) -> dict[tuple[str, str], float]:
    """(column, slice) -> value."""
    return {(row["name"], row["slice"]): float(row["value"]) for row in rows}


def test_the_recall_of_the_order_by_one_score_alone(tmp_path: Path) -> None:
    rows = strength_rows("W", table(tmp_path, ROWS), LABELS, ["seq_dot", "icf_pair_score"], 2)
    assert all(tuple(row) == VALUE_COLUMNS and row["kind"] == "strength" for row in rows)
    values = values_of(rows)
    assert values[("seq_dot", "all")] == 0.5
    assert values[("seq_dot", "no_history")] == 1.0
    assert values[("seq_dot", "new_article")] == 0.0
    # By icf_pair_score query 1's first two are 11 and 13: 1/2, and 11 is a new article (1 of 2).
    # Query 2 has no score at all: its candidates stand in the order of the article: 20 is first.
    assert values[("icf_pair_score", "all")] == 0.5
    assert values[("icf_pair_score", "new_article")] == 0.5
    counted = next(row for row in rows if (row["name"], row["slice"]) == ("seq_dot", "all"))
    assert (float(counted["count"]), float(counted["total"])) == (3.0, 1.5)


def test_the_kept_weeks_deeper_tables_are_read_at_the_ticks_depth(tmp_path: Path) -> None:
    parts = table(tmp_path, ROWS)
    # Without article 13 (depth 1,500) query 1's first two by icf_pair_score are 11 and 10.
    values = values_of(strength_rows("W", parts, LABELS, ["icf_pair_score"], 2, depth=800))
    assert values[("icf_pair_score", "all")] == pytest.approx((1 + 1 + 0) / 3)


def test_a_query_in_two_parts_is_refused(tmp_path: Path) -> None:
    # Then the first k rows cannot be taken part by part.
    split = [ROWS[0][:2], ROWS[0][2:], ROWS[1]]
    with pytest.raises(ValueError, match="more than one part"):
        strength_rows("W", table(tmp_path, split), LABELS, ["seq_dot"], 2)


def test_a_week_without_labels_of_a_slice_has_no_value() -> None:
    labels = WeekLabels(
        LABELS.query_ids, LABELS.label_query, LABELS.label_keys, LABELS.label_rows,
        np.zeros(4, dtype=bool), np.zeros(3, dtype=bool),
    )  # fmt: skip
    keys = pl.DataFrame({"query_id": [1], "article_idx": [10]}, schema={
        "query_id": pl.Int32, "article_idx": pl.Int32})  # fmt: skip
    sums = stage_sums(keys, labels)
    assert (sums["recall_sum"], sums["new_labels"], sums["nohist_queries"]) == (0.5, 0.0, 0.0)
    assert not math.isnan(sums["recall_sum"])
