"""The untrained baselines of the pre-ranker, the D weeks' RRF check, and the misses (v2-s3-m0).

docs/proposal.md §5.7. Two orders of a week's candidates, at each of the lock's four nested
depths (the rows with depth <= d):

    rrf   RRF over the six channels with THAT depth's quotas: sum over the channels whose rank
          is within the depth's quota of 1 / (k + rank) (float64, stored as float32), then per
          query rrf DESC, best rank within the quotas ASC, article_idx ASC (the order of
          hmrec.union_search.rrf, so the D weeks give the lock's RRF Recall@300 exactly)
    r6    the R6 order: tt_dot (the dot of v2's R6 vectors, for every candidate) DESC,
          article_idx ASC; a pair without a dot comes last

Sums per (order, depth, K), pooled by query as in stage 2 (Recall@K = mean over queries of
(labels in the top K) / |L(q)|; every query of the week is in the denominator):

    recall_sum            sum over queries of (labels in the top K) / |L(q)|
    union_recall_sum      the same for every row of the depth (the union recall)
    new_hits, new_union_hits, new_labels      labels of new articles in the top K, in the
                          depth, in all (new-article recall = hits / labels, label-pooled)
    nohist_recall_sum, nohist_union_sum, nohist_queries    the same as recall_sum over the
                          queries of customers without history

Retention at the cut = Recall@cut / union recall (and per slice); the gate compares a slice's
retention with 0.8 x the overall one (hmrec.preranking.tables).

The misses of a D week: the labels no channel of the locked union returns at 1,500, counted by
the classes of hmrec.preranking.answers.miss_classes.

This module imports neither torch nor lightgbm; the labels are passed in.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from hmrec.frozen_candidates.lock import LockDepth
from hmrec.preranking.columns import ARTICLE_IDX, DEPTH, QUERY_ID
from hmrec.preranking.pairs import rank_column
from hmrec.preranking.table import TT_DOT
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.pairs import LABEL_KEY_BITS

ORDERS = ("rrf", "r6")
IS_LABEL, IS_NEW, WEIGHT, NO_HISTORY = "__label", "__new", "__weight", "__no_history"
ORDER_KEY, TIE, POSITION = "__key", "__tie", "__position"
BIG_RANK = 1 << 30
SUM_COLUMNS = (
    "week", "order", "depth", "k", "queries", "labels", "new_labels", "nohist_queries",
    "recall_sum", "union_recall_sum", "new_hits", "new_union_hits", "nohist_recall_sum",
    "nohist_union_sum",
)  # fmt: skip
MISS_DIMENSIONS = ("article_slice", "pool_class", "history_relation", "user_slice")
MISS_COLUMNS = ("week", "dimension", "category", "n_labels", "n_missed")
R5_REFIT_COLUMNS = (
    "week", "stored_rows", "rows_score_differs", "max_score_difference", "queries",
    "queries_list_differs", "stored_pairs", "shared_pairs", "new_rows", "quota",
)  # fmt: skip


@dataclass
class WeekSums:
    """The sums of a week (see the module docstring), filled chunk by chunk."""

    queries: int = 0
    labels: int = 0
    new_labels: int = 0
    nohist_queries: int = 0
    top: dict[tuple[str, int, int], np.ndarray] = field(default_factory=dict)
    union: dict[int, np.ndarray] = field(default_factory=dict)
    found_labels: list[np.ndarray] = field(default_factory=list)

    def add_top(self, key: tuple[str, int, int], values: np.ndarray) -> None:
        """Add [recall_sum, new_hits, nohist_recall_sum] of an (order, depth, K)."""
        self.top[key] = self.top.get(key, np.zeros(3)) + values

    def add_union(self, depth: int, values: np.ndarray) -> None:
        """Add [union_recall_sum, new_union_hits, nohist_union_sum] of a depth."""
        self.union[depth] = self.union.get(depth, np.zeros(3)) + values


def query_table(labels: WeekLabels) -> pl.DataFrame:
    """One row per query of the week: query_id, its weight 1 / |L(q)| and no_history."""
    counts = labels.labels_per_query.astype(np.float64)
    if (counts == 0).any():
        raise ValueError("a query of the week has no label")
    return pl.DataFrame({
        QUERY_ID: labels.query_ids, WEIGHT: 1.0 / counts, NO_HISTORY: labels.no_history,
    })  # fmt: skip


def with_flags(rows: pl.DataFrame, labels: WeekLabels, queries: pl.DataFrame) -> pl.DataFrame:
    """The rows with __label, __new (a label of a new article), __weight and __no_history."""
    keys = (rows[QUERY_ID].to_numpy().astype(np.int64) << LABEL_KEY_BITS) | rows[
        ARTICLE_IDX
    ].to_numpy().astype(np.int64)
    position = np.searchsorted(labels.label_keys, keys)
    inside = position < labels.label_keys.size
    found = np.zeros(keys.size, dtype=bool)
    found[inside] = labels.label_keys[position[inside]] == keys[inside]
    new = np.zeros(keys.size, dtype=bool)
    new[found] = labels.new_article[position[found]]
    flagged = rows.with_columns(pl.Series(IS_LABEL, found), pl.Series(IS_NEW, new))
    return flagged.join(queries, on=QUERY_ID, how="left", maintain_order="left")


def rrf_order(depth: LockDepth, k: int) -> list[pl.Expr]:
    """The RRF key and its tie-break at a depth: (rrf as float32, best rank within quotas)."""
    total = pl.lit(0.0, dtype=pl.Float64)
    best = pl.lit(BIG_RANK, dtype=pl.Int64)
    for channel, quota in depth.quotas.items():
        rank = pl.col(rank_column(channel))
        within = rank.is_not_nan() & (rank <= quota)
        total = total + pl.when(within).then(1.0 / (k + rank.cast(pl.Float64))).otherwise(0.0)
        best = pl.min_horizontal(
            best, pl.when(within).then(rank.cast(pl.Int64)).otherwise(BIG_RANK)
        )
    return [total.cast(pl.Float32).alias(ORDER_KEY), best.alias(TIE)]


def ranked(rows: pl.DataFrame, order: str, depth: LockDepth, k: int) -> pl.DataFrame:
    """The depth's rows sorted in the order, with each row's 0-based position in its query."""
    inside = rows.filter(pl.col(DEPTH) <= depth.budget)
    if order == "rrf":
        keyed = inside.with_columns(rrf_order(depth, k))
        by, descending = [QUERY_ID, ORDER_KEY, TIE, ARTICLE_IDX], [False, True, False, False]
    else:
        keyed = inside.with_columns(pl.col(TT_DOT).fill_nan(None).alias(ORDER_KEY))
        by, descending = [QUERY_ID, ORDER_KEY, ARTICLE_IDX], [False, True, False]
    ordered = keyed.sort(by, descending=descending, nulls_last=True)
    return ordered.with_columns(pl.int_range(pl.len()).over(QUERY_ID).alias(POSITION))


def flagged_sums(rows: pl.DataFrame) -> np.ndarray:
    """[sum of the weights of the label rows, new-article labels, the same over no-history]."""
    hits = rows.filter(pl.col(IS_LABEL))
    return np.array([
        float(hits[WEIGHT].sum()), float(hits[IS_NEW].sum()),
        float(hits.filter(pl.col(NO_HISTORY))[WEIGHT].sum()),
    ])  # fmt: skip


def add_chunk(
    sums: WeekSums, rows: pl.DataFrame, depths: Sequence[LockDepth], ks: Sequence[int], k: int
) -> None:
    """Add a chunk of flagged rows (with_flags) to the week's sums, at every depth and K."""
    for depth in depths:
        sums.add_union(depth.budget, flagged_sums(rows.filter(pl.col(DEPTH) <= depth.budget)))
        for order in ORDERS:
            ordered = ranked(rows, order, depth, k)
            for top in ks:
                values = flagged_sums(ordered.filter(pl.col(POSITION) < top))
                sums.add_top((order, depth.budget, top), values)
    found = rows.filter(pl.col(IS_LABEL))
    keys = (found[QUERY_ID].to_numpy().astype(np.int64) << LABEL_KEY_BITS) | found[
        ARTICLE_IDX
    ].to_numpy().astype(np.int64)
    sums.found_labels.append(keys)


def start_sums(labels: WeekLabels) -> WeekSums:
    """The week's sums with its totals (queries, labels, new labels, no-history queries)."""
    return WeekSums(
        queries=int(labels.query_ids.size), labels=int(labels.label_keys.size),
        new_labels=int(labels.new_article.sum()), nohist_queries=int(labels.no_history.sum()),
    )  # fmt: skip


def sum_rows(week: str, sums: WeekSums) -> list[dict[str, str]]:
    """The rows of baseline_sums_{week}.csv, one per (order, depth, K)."""
    rows = []
    for (order, depth, top), values in sorted(sums.top.items()):
        union = sums.union[depth]
        rows.append({
            "week": week, "order": order, "depth": str(depth), "k": str(top),
            "queries": str(sums.queries), "labels": str(sums.labels),
            "new_labels": str(sums.new_labels), "nohist_queries": str(sums.nohist_queries),
            "recall_sum": repr(float(values[0])), "union_recall_sum": repr(float(union[0])),
            "new_hits": str(int(values[1])), "new_union_hits": str(int(union[1])),
            "nohist_recall_sum": repr(float(values[2])), "nohist_union_sum": repr(float(union[2])),
        })  # fmt: skip
    return rows


def miss_rows(week: str, classes: pl.DataFrame, sums: WeekSums) -> list[dict[str, str]]:
    """The rows of misses_{week}.csv: per class, its labels and the labels the union misses.

    Args:
        week: The D week.
        classes: hmrec.preranking.answers.miss_classes of the week.
        sums: The week's sums, holding the keys of the labels the union returns.
    """
    found = np.concatenate(sums.found_labels) if sums.found_labels else np.zeros(0, np.int64)
    keys = (classes[QUERY_ID].to_numpy().astype(np.int64) << LABEL_KEY_BITS) | classes[
        ARTICLE_IDX
    ].to_numpy().astype(np.int64)
    missed = classes.with_columns(pl.Series("__missed", ~np.isin(keys, found)))
    rows = []
    for dimension in MISS_DIMENSIONS:
        counts = missed.group_by(dimension).agg(
            pl.len().alias("n_labels"), pl.col("__missed").sum().alias("n_missed")
        ).sort(dimension)  # fmt: skip
        for category, n_labels, n_missed in counts.iter_rows():
            rows.append({"week": week, "dimension": dimension, "category": str(category),
                         "n_labels": str(n_labels), "n_missed": str(n_missed)})  # fmt: skip
    return rows
