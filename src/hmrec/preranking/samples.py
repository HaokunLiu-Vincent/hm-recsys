"""The training samples of the pre-ranker (v2-s3-m0; docs/proposal.md §5.7).

From the pairs of a chunk of queries (the lock's union at 1,500) and the week's labels:

    positives   every pair of the union that is a label of the week. A label that recall did
                not return is never added (docs/proposal.md §4).
    negatives   up to negatives_per_positive x P(q) of the query's other pairs, where P(q) is
                its positives, drawn without replacement by a generator seeded by
                (seed, query_id): numpy's default_rng([seed, query_id]).permutation over the
                query's negatives in article_idx order, so the draw depends only on the seed,
                the query and its pairs.
    no row      for a query without a positive in the union.

A query's rows are stored in drawn order: its positives (article_idx ascending, draw -1), then
its negatives in the order drawn (draw 0, 1, ...). So for every m of the nested counts the
first P(q) * (1 + m) rows of a query (fewer if it has fewer negatives) are the sample with m
negatives per positive: nested_mask keeps them. Each row also carries its depth (the table's
column), so a model trained at a shallower depth keeps the rows of that depth.

This module imports neither torch nor lightgbm. The labels are passed in.
"""

import numpy as np
import polars as pl

from hmrec.preranking.columns import DRAW, LABEL, POSITIVES, QUERY_ID
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.pairs import LABEL_KEY_BITS


def label_flags(query_ids: np.ndarray, articles: np.ndarray, labels: WeekLabels) -> np.ndarray:
    """Mask bool [P]: the pair (query_ids[i], articles[i]) is a label of the week."""
    keys = (query_ids.astype(np.int64) << LABEL_KEY_BITS) | articles.astype(np.int64)
    position = np.searchsorted(labels.label_keys, keys)
    inside = position < labels.label_keys.size
    found = np.zeros(keys.size, dtype=bool)
    found[inside] = labels.label_keys[position[inside]] == keys[inside]
    return found


def query_draw(seed: int, query_id: int, negatives: np.ndarray, count: int) -> np.ndarray:
    """The first `count` negatives (row positions) of the query's seeded draw.

    Args:
        seed: The sampling seed.
        query_id: The query; the generator is default_rng([seed, query_id]).
        negatives: int64 [N]: the rows of the query's negatives, in article_idx order.
        count: How many to draw (at most N).
    """
    generator = np.random.default_rng([seed, query_id])
    return negatives[generator.permutation(negatives.size)[:count]]


def sample_rows(
    pairs: pl.DataFrame, is_label: np.ndarray, seed: int, per_positive: int
) -> pl.DataFrame:
    """The sample of a chunk of queries (see the module docstring).

    Args:
        pairs: One row per pair, sorted by (query_id, article_idx); query_id, article_idx and
            any other columns (they are kept).
        is_label: bool [P], aligned with `pairs`.
        seed: The sampling seed.
        per_positive: Negatives per positive (the largest of the nested counts).

    Returns:
        The sampled rows of `pairs`, in drawn order, with label (int8), draw (int32) and
        query_positives (int16).
    """
    query_ids = pairs[QUERY_ID].to_numpy()
    starts = np.flatnonzero(np.r_[True, query_ids[1:] != query_ids[:-1]])
    ends = np.r_[starts[1:], query_ids.size]
    rows, draws, positives = [], [], []
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        flags = is_label[start:end]
        n_positive = int(flags.sum())
        if n_positive == 0:
            continue
        positive_rows = start + np.flatnonzero(flags)
        negative_rows = start + np.flatnonzero(~flags)
        count = min(negative_rows.size, per_positive * n_positive)
        drawn = query_draw(seed, int(query_ids[start]), negative_rows, count)
        rows += [positive_rows, drawn]
        draws += [np.full(n_positive, -1, dtype=np.int32), np.arange(count, dtype=np.int32)]
        positives.append(np.full(n_positive + count, n_positive, dtype=np.int16))
    if not rows:
        return pairs.head(0).with_columns(
            pl.lit(0, dtype=pl.Int8).alias(LABEL), pl.lit(0, dtype=pl.Int32).alias(DRAW),
            pl.lit(0, dtype=pl.Int16).alias(POSITIVES),
        )  # fmt: skip
    taken = np.concatenate(rows)
    return pairs[taken].with_columns(
        pl.Series(LABEL, is_label[taken].astype(np.int8)),
        pl.Series(DRAW, np.concatenate(draws)),
        pl.Series(POSITIVES, np.concatenate(positives)),
    )


def nested_mask(negatives_per_positive: int) -> pl.Expr:
    """The rows of the nested sample with this many negatives per positive (a prefix per query)."""
    limit = pl.col(POSITIVES).cast(pl.Int64) * negatives_per_positive
    return (pl.col(LABEL) == 1) | (pl.col(DRAW).cast(pl.Int64) < limit)


def positive_queries(pairs: pl.DataFrame, is_label: np.ndarray) -> int:
    """The queries of the chunk with at least one positive in the union."""
    return int(pairs.filter(pl.Series(is_label)).select(pl.col(QUERY_ID).n_unique()).item())
