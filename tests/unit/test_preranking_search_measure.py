"""hmrec.preranking.search_measure: the top K by a partition equals m0's sort (v2-s3-m1).

m0's measure (hmrec.preranking.measure.ranked, order "r6") sorts each query by tt_dot DESC,
article_idx ASC (NaN last) and adds the label weights of the first K rows. The new measure
must give the same sums for any scores: ties, NaN, -0.0, queries shorter than K, depths.
The hand case: query 7 of test_preranking_measure (three labels, 99 not in the union).
"""

import numpy as np
import polars as pl
import pytest
from test_preranking_measure import DOTS, LABELS, flagged
from test_preranking_pairs import DEPTHS

from hmrec.frozen_candidates.lock import LockDepth
from hmrec.preranking.measure import (
    add_chunk,
    query_table,
    start_sums,
    with_flags,
)
from hmrec.preranking.search_measure import (
    add_scored,
    add_union,
    order_keys,
    part_rows,
    query_layout,
)
from hmrec.recall_search.measure import WeekLabels

KEY = 1 << 32


def test_the_hand_case_gives_m0s_sums() -> None:
    rows = flagged()
    sums_m0 = start_sums(LABELS)
    add_chunk(sums_m0, rows, DEPTHS, (1, 2, 5, 6), 60)
    sums = start_sums(LABELS)
    part = part_rows(rows["query_id"].to_numpy(), rows["article_idx"].to_numpy(),
                     rows["depth"].to_numpy(), LABELS)  # fmt: skip
    add_union(sums, part, [d.budget for d in DEPTHS])
    add_scored(sums, part, ("r6", np.array(DOTS, np.float32)), ([d.budget for d in DEPTHS],
                                                              (1, 2, 5, 6)))  # fmt: skip
    for key, values in sums.top.items():
        assert values.tolist() == pytest.approx(sums_m0.top[key].tolist()), key
    for depth, values in sums.union.items():
        assert values.tolist() == pytest.approx(sums_m0.union[depth].tolist())


def random_week(seed: int) -> tuple[pl.DataFrame, WeekLabels]:
    """Queries of 1-40 rows with tied, NaN and signed-zero scores, depths and labels."""
    rng = np.random.default_rng(seed)
    query_ids, articles = [], []
    for query in range(30):
        n = int(rng.integers(1, 41))
        query_ids += [query] * n
        articles += sorted(rng.choice(1000, size=n, replace=False).tolist())
    scores = rng.choice(np.array([0.5, 0.25, -0.0, 0.0, np.nan, -1.0, 2.0], np.float32),
                        size=len(articles))  # fmt: skip
    scores = np.where(rng.random(len(articles)) < 0.5, rng.normal(size=len(articles)), scores)
    rows = pl.DataFrame({
        "query_id": np.array(query_ids, np.int32), "article_idx": np.array(articles, np.int32),
        "depth": rng.choice(np.array([800, 1000, 1500], np.int16), size=len(articles)),
        "tt_dot": scores.astype(np.float32),
    })  # fmt: skip
    is_label = rng.random(len(articles)) < 0.2
    keys = (np.array(query_ids, np.int64) << 32) | np.array(articles, np.int64)
    label_keys = np.sort(keys[is_label])
    label_query = (label_keys >> 32).astype(np.int32)
    queries = np.unique(label_query)
    rows = rows.filter(pl.col("query_id").is_in(queries.tolist()))
    labels = WeekLabels(
        query_ids=queries.astype(np.int32), label_query=label_query, label_keys=label_keys,
        label_rows=np.searchsorted(queries, label_query).astype(np.int64),
        new_article=rng.random(label_keys.size) < 0.5,
        no_history=rng.random(queries.size) < 0.5,
    )  # fmt: skip
    return rows, labels


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_parts_give_m0s_sums(seed: int) -> None:
    rows, labels = random_week(seed)
    depths = (LockDepth(800, {}), LockDepth(1000, {}), LockDepth(1500, {}))
    ks = (1, 3, 10, 30)
    flagged_rows = with_flags(rows, labels, query_table(labels))
    sums_m0 = start_sums(labels)
    add_chunk(sums_m0, flagged_rows, depths, ks, 60)
    sums = start_sums(labels)
    part = part_rows(rows["query_id"].to_numpy(), rows["article_idx"].to_numpy(),
                     rows["depth"].to_numpy(), labels)  # fmt: skip
    add_union(sums, part, [800, 1000, 1500])
    add_scored(sums, part, ("r6", rows["tt_dot"].to_numpy()), ([800, 1000, 1500], ks))
    for depth in (800, 1000, 1500):
        assert sums.union[depth].tolist() == pytest.approx(sums_m0.union[depth].tolist())
        for k in ks:
            mine, theirs = sums.top[("r6", depth, k)], sums_m0.top[("r6", depth, k)]
            assert mine.tolist() == pytest.approx(theirs.tolist(), rel=1e-12), (depth, k)


def test_the_keys_order_scores_down_and_articles_up() -> None:
    scores = np.array([1.0, np.nan, -0.0, 0.0, 2.0, 1.0, -3.0], np.float32)
    articles = np.array([5, 1, 9, 2, 7, 3, 4], np.int64)
    order = np.argsort(order_keys(scores, articles)).tolist()
    # 2.0 (7); 1.0 tie: article 3 then 5; 0.0 and -0.0 tie: article 2 then 9; -3.0; NaN last.
    assert articles[order].tolist() == [7, 3, 5, 2, 9, 4, 1]


def test_rows_of_a_query_must_be_contiguous() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        query_layout(np.array([1, 1, 2, 1], np.int32))
    query_row, position, longest = query_layout(np.array([4, 4, 4, 9, 9], np.int32))
    assert query_row.tolist() == [0, 0, 0, 1, 1] and position.tolist() == [0, 1, 2, 0, 1]
    assert longest == 3


def test_a_query_outside_the_week_is_refused() -> None:
    labels = WeekLabels(np.array([1], np.int32), np.array([1], np.int32),
                        np.array([KEY + 3], np.int64), np.array([0]), np.array([False]),
                        np.array([False]))  # fmt: skip
    with pytest.raises(ValueError, match="not one of the week's queries"):
        part_rows(np.array([2], np.int32), np.array([3], np.int32), np.array([800], np.int16),
                  labels)  # fmt: skip
