"""The RRF top and the overlap against a direct computation (hmrec.union_search.rrf; v2-s2-m3).

The direct RRF order is v2-s1-m1's (hmrec.recall_diagnosis.measure.rrf_top_pairs): rrf summed in
float64 in the channels' order and stored as float32, then per query rrf DESC, best rank ASC,
article_idx ASC, sorted with np.lexsort. The ranks are drawn so that many pairs tie on rrf.
"""

import numpy as np
import pytest
import torch

from hmrec.union_search.pairs import WeekPairs
from hmrec.union_search.rrf import (
    chunk_tensors,
    quota_vector,
    rrf_keys,
    top_mask,
    week_overlap,
    week_rrf_hits,
)

CHANNELS = ("c0", "c1", "c2", "c3")
K, TOP = 60, 5


def random_week(seed: int = 0, n_queries: int = 30) -> WeekPairs:
    """Up to 12 pairs per query, ranks 1..8 in a few channels (many ties)."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(0, 13, n_queries)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    n_pairs = int(offsets[-1])
    ranks = np.where(rng.random((n_pairs, 4)) < 0.5, rng.integers(1, 9, (n_pairs, 4)), 0)
    ranks[ranks.sum(axis=1) == 0, 0] = 3
    articles = np.concatenate([np.sort(rng.choice(200, n, replace=False)) for n in lengths])
    is_label = rng.random(n_pairs) < 0.3
    query_rows = np.repeat(np.arange(n_queries), lengths)
    n_labels = np.maximum(np.bincount(query_rows[is_label], minlength=n_queries), 1) + 1
    return WeekPairs(
        fold="D1", channels=CHANNELS, query_ids=np.arange(n_queries, dtype=np.int32),
        offsets=offsets, articles=articles.astype(np.int32), ranks=ranks.astype(np.int16),
        is_label=is_label, n_labels=n_labels.astype(np.int64),
        label_pair=np.flatnonzero(is_label).astype(np.int64),
        label_query=query_rows[is_label].astype(np.int64),
        new_article=np.zeros(int(is_label.sum()), dtype=bool),
        no_history=np.zeros(n_queries, dtype=bool),
    )  # fmt: skip


def direct_top(week: WeekPairs, quotas: np.ndarray) -> np.ndarray:
    """Bool [P]: the RRF top of every query, by np.lexsort (v2-s1-m1's order)."""
    scores = np.zeros(week.n_pairs, dtype=np.float64)
    best = np.full(week.n_pairs, 10_000, dtype=np.int64)
    kept = np.zeros(week.n_pairs, dtype=bool)
    for column, quota in enumerate(quotas):
        rank = week.ranks[:, column].astype(np.int64)
        inside = (rank > 0) & (rank <= quota)
        scores[inside] += 1.0 / (K + rank[inside])
        best[inside] = np.minimum(best[inside], rank[inside])
        kept |= inside
    stored = scores.astype(np.float32)
    rows = np.flatnonzero(kept)
    query_rows = week.query_rows
    order = rows[np.lexsort((week.articles[rows], best[rows], -stored[rows], query_rows[rows]))]
    first = np.searchsorted(query_rows[order], query_rows[order], side="left")
    top = np.zeros(week.n_pairs, dtype=bool)
    top[order[(np.arange(order.size) - first) < TOP]] = True
    return top


@pytest.mark.parametrize("quotas", [(8, 8, 8, 8), (4, 0, 6, 2), (2, 2, 0, 0), (0, 0, 0, 8)])
def test_the_top_equals_the_direct_order(quotas: tuple[int, ...]) -> None:
    week = random_week()
    vector = np.array(quotas, dtype=np.int64)
    chunk = chunk_tensors(week, 0, week.query_ids.size, K)
    ours = top_mask(chunk, rrf_keys(chunk, vector), TOP).numpy()
    assert np.array_equal(ours, direct_top(week, vector))
    # The RRF hits of the week, chunked in 7 queries: the direct top's labels, weighted.
    hits = week_rrf_hits(week, [vector], (K, TOP), 7)[0]
    direct = np.bincount(week.query_rows[direct_top(week, vector) & week.is_label], minlength=30)
    assert hits == pytest.approx(float(np.sum(direct / week.n_labels)))


def test_the_top_equals_the_direct_order_with_ranks_up_to_1500() -> None:
    # The second run of part A reads ranks up to 1,500, above the first run's 1,023: the key's
    # 11 rank bits must still give v2-s1-m1's order. Ranks 1..8 are spread to 1..1,496, so the
    # best rank still ties and breaks ties, and rrf differs between ranks.
    week = random_week(seed=2)
    deep = np.where(week.ranks > 0, week.ranks.astype(np.int64) * 187, 0).astype(np.int16)
    week = WeekPairs(**{**week.__dict__, "ranks": deep})
    vector = np.array([1500, 1500, 935, 1500], dtype=np.int64)
    chunk = chunk_tensors(week, 0, week.query_ids.size, K)
    ours = top_mask(chunk, rrf_keys(chunk, vector), TOP).numpy()
    assert int(deep.max()) > 1023
    assert np.array_equal(ours, direct_top(week, vector))


def test_the_overlap_counts_every_pair_and_label() -> None:
    week = random_week(seed=1)
    vector = np.array([8, 4, 0, 8], dtype=np.int64)
    overlap = week_overlap(week, vector, 4)
    inside = (week.ranks > 0) & (week.ranks <= vector[None, :])
    count = inside.sum(axis=1)
    assert overlap.rows.tolist() == inside.sum(axis=0).tolist()
    assert overlap.unique_rows.tolist() == (inside & (count == 1)[:, None]).sum(axis=0).tolist()
    assert overlap.shared.tolist() == (inside.T.astype(int) @ inside.astype(int)).tolist()
    assert overlap.union_pairs == int((count > 0).sum()) and overlap.channel_sum == int(count.sum())
    weights = 1.0 / week.n_labels[week.query_rows]
    expected = ((inside & week.is_label[:, None]) * weights[:, None]).sum(axis=0)
    np.testing.assert_allclose(overlap.hits, expected)


def test_quota_vectors_and_tensors() -> None:
    assert quota_vector(CHANNELS, {"c1": 50}).tolist() == [0, 50, 0, 0]
    with pytest.raises(ValueError):
        quota_vector(CHANNELS, {"c9": 50})
    # 11 bits for the best rank (the second run of part A reads up to 1,500): 2,047 at most.
    assert quota_vector(CHANNELS, {"c0": 1500}).tolist() == [1500, 0, 0, 0]
    with pytest.raises(ValueError):
        quota_vector(CHANNELS, {"c0": 2048})
    chunk = chunk_tensors(random_week(), 0, 30, K)
    assert chunk.ranks.dtype == torch.int16 and len(chunk.terms) == 4
