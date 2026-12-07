"""The ranker's samples of a panel week (v2-s4-m0, item 6; docs/proposal.md §5.10).

One written set per week of F1-F4 and V1-V4, aligned row for row with the wide table's parts
(ranking/{week}/samples/, part c holds exactly the rows of the wide table's part c, in its
order). Its columns:

    query_id, article_idx   the wide table's keys (int32), compared with them part by part
    label                   int8: 1 if the pair was bought in the week
    query_positives         int16: the query's positives in its panel
    negative_order          int32: -1 for a positive; for a negative, its place in v1's draw:
                            a generator seeded by (seed, query_id) permutes the query's
                            negatives in article_idx order (hmrec.ranker.sampling.negative_orders,
                            v1's per_query_seeded_shuffle, configs/locks/ranker.lock.yaml)

Two readings of the one set (m1 compares them):

    negatives_per_positive  rows with query_positives > 0 and negative_order < 40 x
                            query_positives: v1's sampling, min(negatives, 40 x positives)
    whole panel             every row with query_positives > 0

A query without a positive in its panel gives no training row (v1's rule). The labels are read
by the job (hmrec.ranking.answers), never by the feature code: the wide table holds none.

This module imports neither torch nor lightgbm; the labels are passed in.
"""

import numpy as np
import polars as pl

from hmrec.preranking.samples import label_flags
from hmrec.ranker.sampling import negative_orders
from hmrec.ranking.columns import ARTICLE_IDX, KEYS, QUERY_ID
from hmrec.recall_search.measure import WeekLabels

LABEL, POSITIVES, NEGATIVE_ORDER = "label", "query_positives", "negative_order"
SAMPLE_SCHEMA = pl.Schema({
    QUERY_ID: pl.Int32(), ARTICLE_IDX: pl.Int32(), LABEL: pl.Int8(), POSITIVES: pl.Int16(),
    NEGATIVE_ORDER: pl.Int32(),
})  # fmt: skip


def sample_index(keys: pl.DataFrame, labels: WeekLabels, seed: int) -> pl.DataFrame:
    """The samples of one part of the wide table (see the module docstring).

    Args:
        keys: The part's query_id and article_idx, sorted by (query_id, article_idx).
        labels: The week's labels.
        seed: v1's sampling seed.

    Raises:
        ValueError: If the keys are not sorted by query_id (v1's draw needs it).
    """
    query_ids = keys[QUERY_ID].to_numpy()
    is_label = label_flags(query_ids, keys[ARTICLE_IDX].to_numpy(), labels).astype(np.int8)
    order = negative_orders(query_ids, is_label, seed)
    frame = keys.select(KEYS).with_columns(
        pl.Series(LABEL, is_label, dtype=pl.Int8), pl.Series(NEGATIVE_ORDER, order, dtype=pl.Int32)
    )
    positives = pl.col(LABEL).cast(pl.Int32).sum().over(QUERY_ID).cast(pl.Int16).alias(POSITIVES)
    return frame.with_columns(positives).select(list(SAMPLE_SCHEMA))


def negatives_mask(negatives_per_positive: int) -> pl.Expr:
    """The rows of v1's sampling: every positive and min(negatives, n x positives) negatives."""
    limit = pl.col(POSITIVES).cast(pl.Int64) * negatives_per_positive
    return (pl.col(POSITIVES) > 0) & (pl.col(NEGATIVE_ORDER).cast(pl.Int64) < limit)


def whole_panel_mask() -> pl.Expr:
    """Every row of a query with a positive in its panel."""
    return pl.col(POSITIVES) > 0


def same_keys(sample: pl.DataFrame, wide_keys: pl.DataFrame) -> bool:
    """True if the sample part holds the wide part's keys in the same order."""
    return sample.select(KEYS).equals(wide_keys.select(KEYS))
