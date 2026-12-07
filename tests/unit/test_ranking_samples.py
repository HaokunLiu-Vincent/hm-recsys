"""The ranker's samples (hmrec.ranking.samples): one set, two readings, v1's draw, by hand.

Three queries of a panel: query 1 has 6 rows with one positive (article 12), query 2 has 3 rows
and no positive, query 3 has 4 rows with two positives (31, 33). With 2 negatives per positive,
v1's sampling (hmrec.ranker.sampling.sample_chunk on the same rows) keeps the positive and 2
negatives of query 1 and every row of query 3 (4 <= 2 x 2 + 2); the reading must give exactly
its rows. The whole-panel reading keeps every row of queries 1 and 3; query 2 gives no row.
"""

import numpy as np
import polars as pl

from hmrec.ranker.sampling import sample_chunk
from hmrec.ranking.samples import (
    SAMPLE_SCHEMA,
    negatives_mask,
    same_keys,
    sample_index,
    whole_panel_mask,
)
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.pairs import LABEL_KEY_BITS

QUERIES = [1] * 6 + [2] * 3 + [3] * 4
ARTICLES = [10, 11, 12, 13, 14, 15, 20, 21, 22, 30, 31, 32, 33]
LABELS = [(1, 12), (2, 99), (3, 31), (3, 33)]


def keys() -> pl.DataFrame:
    return pl.DataFrame({"query_id": QUERIES, "article_idx": ARTICLES},
                        schema={"query_id": pl.Int32, "article_idx": pl.Int32})  # fmt: skip


def week_labels() -> WeekLabels:
    label_keys = np.array([(q << LABEL_KEY_BITS) | a for q, a in LABELS], dtype=np.int64)
    return WeekLabels(
        query_ids=np.array([1, 2, 3], np.int32), label_query=np.array([1, 2, 3, 3], np.int32),
        label_keys=label_keys, label_rows=np.array([0, 1, 2, 2], np.int64),
        new_article=np.zeros(4, bool), no_history=np.zeros(3, bool),
    )  # fmt: skip


def test_the_set_and_its_two_readings() -> None:
    sample = sample_index(keys(), week_labels(), 42)
    assert sample.schema == SAMPLE_SCHEMA and same_keys(sample, keys())
    assert sample["label"].to_list() == [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]
    assert sample["query_positives"].to_list() == [1] * 6 + [0] * 3 + [2] * 4
    assert (sample.filter(pl.col("label") == 1)["negative_order"] == -1).all()
    labels = pl.DataFrame({"query_id": [1, 2, 3, 3], "article_idx": [12, 99, 31, 33]},
                          schema={"query_id": pl.Int32, "article_idx": pl.Int32})  # fmt: skip
    v1 = sample_chunk(keys(), labels, 42, [2])[2]
    forty = (
        sample.filter(negatives_mask(2))
        .select("query_id", "article_idx")
        .sort("query_id", "article_idx")
    )
    assert forty.equals(v1.select("query_id", "article_idx").sort("query_id", "article_idx"))
    whole = sample.filter(whole_panel_mask())
    assert whole["query_id"].unique().sort().to_list() == [1, 3] and whole.height == 10
