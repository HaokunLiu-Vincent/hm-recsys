"""hmrec.preranking.samples: the training samples (v2-s3-m0; AGENTS.md §7, the sampling test).

- Every positive of the union is kept; a label the union does not hold is never added.
- A query draws min(its negatives, 160 x its positives) negatives; a query without a positive
  gives no row.
- The draw is reproducible and depends only on (seed, query_id) and the query's pairs.
- The nested samples are prefixes: for m in (40, 80) the first P(1 + m) rows of a query are
  exactly the rows nested_mask(m) keeps.
"""

import numpy as np
import polars as pl

from hmrec.preranking.samples import label_flags, nested_mask, query_draw, sample_rows
from hmrec.recall_search.measure import WeekLabels

SEED = 42


def week(sizes: dict[int, int], positives: dict[int, list[int]]) -> tuple[pl.DataFrame, np.ndarray]:
    """Pairs of queries with `sizes[q]` articles 0..n-1, and the label flags of `positives`."""
    query_ids = [q for q, n in sizes.items() for _ in range(n)]
    articles = [a for n in sizes.values() for a in range(n)]
    pairs = pl.DataFrame({"query_id": query_ids, "article_idx": articles},
                         schema={"query_id": pl.Int32, "article_idx": pl.Int32})  # fmt: skip
    flags = np.array([a in positives.get(q, []) for q, a in zip(query_ids, articles, strict=True)])
    return pairs, flags


def test_every_positive_and_the_right_number_of_negatives() -> None:
    pairs, flags = week({1: 500, 2: 30, 3: 50}, {1: [3, 7], 2: [0]})
    sample = sample_rows(pairs, flags, SEED, 160)
    by_query = {q: frame for (q,), frame in sample.group_by("query_id")}
    assert sorted(by_query) == [1, 2]  # query 3 has no positive: no row
    assert by_query[1]["label"].sum() == 2 and by_query[1].height == 2 + 320
    assert by_query[2]["label"].sum() == 1 and by_query[2].height == 1 + 29  # every negative
    assert sample["query_positives"].to_list()[:3] == [2, 2, 2]


def test_a_label_outside_the_union_is_never_added() -> None:
    pairs, flags = week({1: 20}, {1: [2]})
    labels = WeekLabels(
        query_ids=np.array([1], np.int32), label_query=np.array([1, 1], np.int32),
        label_keys=np.array([(1 << 32) | 2, (1 << 32) | 99], np.int64),
        label_rows=np.array([0, 0], np.int64), new_article=np.array([False, False]),
        no_history=np.array([False]),
    )  # fmt: skip
    flags = label_flags(pairs["query_id"].to_numpy(), pairs["article_idx"].to_numpy(), labels)
    sample = sample_rows(pairs, flags, SEED, 160)
    assert sample.filter(pl.col("label") == 1)["article_idx"].to_list() == [2]
    assert 99 not in sample["article_idx"].to_list()


def test_the_draw_is_reproducible_and_seeded_by_query() -> None:
    pairs, flags = week({1: 300, 2: 300}, {1: [5], 2: [5]})
    first = sample_rows(pairs, flags, SEED, 160)
    assert first.equals(sample_rows(pairs, flags, SEED, 160))
    alone = sample_rows(pairs.filter(pl.col("query_id") == 2), flags[300:], SEED, 160)
    assert first.filter(pl.col("query_id") == 2).equals(alone)
    other = sample_rows(pairs, flags, SEED + 1, 160)
    assert not first.equals(other)
    negatives = np.flatnonzero(~flags[:300])
    expected = query_draw(SEED, 1, negatives, 160)
    drawn = first.filter((pl.col("query_id") == 1) & (pl.col("label") == 0))["article_idx"]
    assert drawn.to_list() == pairs["article_idx"].to_numpy()[expected].tolist()


def test_the_nested_samples_are_prefixes() -> None:
    pairs, flags = week({1: 1000, 2: 60, 3: 400}, {1: [1, 2, 3], 2: [4], 3: [0, 9]})
    sample = sample_rows(pairs, flags, SEED, 160)
    for count in (40, 80):
        kept = sample.with_row_index("row").filter(nested_mask(count))
        for (query,), rows in sample.with_row_index("row").group_by("query_id"):
            positives = int(rows["query_positives"][0])
            size = min(rows.height, positives * (1 + count))
            prefix = rows.sort("row").head(size)["row"].to_list()
            assert kept.filter(pl.col("query_id") == query)["row"].to_list() == prefix
