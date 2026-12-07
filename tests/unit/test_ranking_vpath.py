"""The V path (hmrec.ranking.vpath): the table at the locked depth and the lock's sampling.

A hand example of two queries at 1,500: query 1 has articles 10..15 with depths
[800, 800, 1000, 800, 1500, 800] and labels at 11 (depth 800) and 14 (depth 1500), so P = 2;
query 2 has articles 20..22, all at 800, and no label (no sample row). The draw is stage 3's
(seed 42, 3 negatives per positive drawn); the lock keeps 1 negative per positive and depth
<= 800. The kept rows must be exactly stage 3's sample of these pairs filtered by the lock's
row filter (hmrec.preranking.search_inputs.row_filter), with every column of the table.
"""

import numpy as np
import polars as pl
import pytest

from hmrec.preranking.samples import sample_rows
from hmrec.preranking.search_inputs import row_filter
from hmrec.ranking.vpath import kept_pairs, sample_part, table_part

QUERIES = [1] * 6 + [2] * 3
ARTICLES = [10, 11, 12, 13, 14, 15, 20, 21, 22]
DEPTHS = [800, 800, 1000, 800, 1500, 800, 800, 800, 800]


def pairs() -> pl.DataFrame:
    return pl.DataFrame({"query_id": QUERIES, "article_idx": ARTICLES, "depth": DEPTHS},
                        schema={"query_id": pl.Int32, "article_idx": pl.Int32,
                                "depth": pl.Int16})  # fmt: skip


def rows_of(kept: pl.DataFrame) -> pl.DataFrame:
    """A stand-in of stage 3's table_rows: one more column, a value per row."""
    return kept.with_columns((pl.col("article_idx") * 2).cast(pl.Float32).alias("feature"))


def test_the_table_keeps_the_rows_at_the_locked_depth() -> None:
    table = table_part(pairs(), 800, rows_of)
    assert table["article_idx"].to_list() == [10, 11, 13, 15, 20, 21, 22]
    assert kept_pairs(pairs(), 1000).height == 8


def test_the_samples_are_stage_3s_draw_kept_by_the_locks_filter() -> None:
    is_label = np.isin(np.array(ARTICLES), [11, 14])
    table = table_part(pairs(), 800, rows_of)
    sample = sample_part(pairs(), is_label, table, (42, 3, 1, 800))
    expected = sample_rows(pairs(), is_label, 42, 3).filter(row_filter(1, 800))
    assert sample.select("query_id", "article_idx", "label", "draw", "query_positives").equals(
        expected.select("query_id", "article_idx", "label", "draw", "query_positives")
    )
    assert sample.columns == [*table.columns, "label", "draw", "query_positives"]
    assert 14 not in sample["article_idx"].to_list()  # a positive deeper than 800 is dropped
    assert set(sample["query_id"].to_list()) == {1}  # query 2 has no positive
    assert sample["query_positives"].unique().to_list() == [2]  # P counts the depth-1500 one
    assert sample["feature"].to_list() == [2.0 * a for a in sample["article_idx"].to_list()]


def test_a_sampled_row_missing_from_the_table_is_refused() -> None:
    is_label = np.isin(np.array(ARTICLES), [11])
    table = table_part(pairs(), 800, rows_of).filter(pl.col("article_idx") != 11)
    with pytest.raises(ValueError, match="not in the table part"):
        sample_part(pairs(), is_label, table, (42, 3, 3, 800))
