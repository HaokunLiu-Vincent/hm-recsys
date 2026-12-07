"""The untrained baselines on V1-V4 (v2-s4-m0, item 7; docs/proposal.md §5.10).

MAP@12 of three orders of each V week's panel, with every query of the week in the denominator
(a query whose panel holds no label scores 0): v1's AP@12 (hmrec.eval.metrics,
average_precision_at_k: the denominator min(12, |G_q|)).

    prerank       the panel's order (prerank_rank 1..12)
    rrf           rrf_score DESC, best_rank ASC, article_idx ASC over the panel's rows (v1's
                  RRF order; rrf_score over the six locked channels at 1,500)
    upper_bound   every positive of the panel ranked first: AP@12 = min(h, 12) / min(12, |G_q|),
                  h the query's labels in its panel

Slices (configs/v2/ranking.yaml):

    all           every query, all its labels
    no_history    the queries whose customer bought nothing before the anchor, all their labels
    new_article   the new-article labels (first sale at most 28 days before the anchor): each
                  query with such a label, AP@12 of the same top 12 against those labels only

Each (order, slice) of a week gives a sum of AP@12 and a count of queries; the pooled value
of several weeks is the sum over the weeks divided by the count (pooled by query, the primary
statistic), and the weekly mean is the mean of the weeks' values.

This module imports neither torch nor lightgbm; the labels are passed in.
"""

from collections.abc import Mapping, Sequence

import polars as pl

from hmrec.eval.metrics import FOLD, RANK, VALUE, average_precision_at_k
from hmrec.eval.slices import ARTICLE_SLICE, USER_SLICE
from hmrec.preranking.answers import WeekAnswers
from hmrec.ranking.columns import ARTICLE_IDX, KEYS, QUERY_ID

ORDERS = ("prerank", "rrf", "upper_bound")
SLICES = ("all", "no_history", "new_article")
ORDER_COLUMNS = (QUERY_ID, ARTICLE_IDX, "prerank_rank", "rrf_score", "best_rank")
BASELINE_COLUMNS = ("week", "order", "slice", "queries", "ap_sum", "map_at_k", "k")


def order_predictions(frame: pl.DataFrame, order: str, k: int) -> pl.DataFrame:
    """The top k of each query by an order: query_id, article_idx, rank (1..k).

    Args:
        frame: The panel's rows with prerank_rank, rrf_score and best_rank.
        order: "prerank" or "rrf".
        k: The cut (12).
    """
    if order == "prerank":
        ordered = frame.sort(QUERY_ID, "prerank_rank")
    elif order == "rrf":
        ordered = frame.sort([QUERY_ID, "rrf_score", "best_rank", ARTICLE_IDX],
                             descending=[False, True, False, False])  # fmt: skip
    else:
        raise ValueError(f"no predictions for the order {order}")
    ranked = ordered.with_columns(pl.int_range(1, pl.len() + 1).over(QUERY_ID).alias(RANK))
    return ranked.filter(pl.col(RANK) <= k).select(QUERY_ID, ARTICLE_IDX, RANK)


def slice_labels(answers: WeekAnswers, week: str, name: str) -> pl.DataFrame:
    """The labels of a slice: query_id, fold, article_idx (one row per label pair)."""
    pairs = answers.pairs.select(
        pl.col(QUERY_ID).cast(pl.Int32), pl.col(ARTICLE_IDX).cast(pl.Int32)
    )
    if name == "no_history":
        queries = answers.user_slices.filter(pl.col(USER_SLICE) == "no_history").select(QUERY_ID)
        pairs = pairs.join(queries.cast(pl.Int32), on=QUERY_ID, how="semi")
    elif name == "new_article":
        new = answers.article_slices.filter(pl.col(ARTICLE_SLICE) == "new_article")
        pairs = pairs.join(new.select(KEYS).cast(pl.Int32), on=KEYS, how="semi")
    elif name != "all":
        raise ValueError(f"unknown slice {name}")
    return pairs.with_columns(pl.lit(week).alias(FOLD)).select(QUERY_ID, FOLD, ARTICLE_IDX)


def ap_sum(predictions: pl.DataFrame, labels: pl.DataFrame, k: int) -> tuple[float, int]:
    """(the sum of AP@k over the labels' queries, their number); 0 and 0 without labels."""
    if labels.height == 0:
        return 0.0, 0
    mine = predictions.join(labels.select(QUERY_ID).unique(), on=QUERY_ID, how="semi")
    values = average_precision_at_k(mine, labels, k)
    return float(values[VALUE].sum()), values.height


def upper_bound_sum(frame: pl.DataFrame, labels: pl.DataFrame, k: int) -> tuple[float, int]:
    """(the sum of min(h, k) / min(k, |G_q|) over the labels' queries, their number)."""
    if labels.height == 0:
        return 0.0, 0
    hits = frame.select(KEYS).join(labels.select(KEYS), on=KEYS, how="semi")
    per_query = labels.group_by(QUERY_ID).agg(pl.len().alias("n")).join(
        hits.group_by(QUERY_ID).agg(pl.len().alias("h")), on=QUERY_ID, how="left"
    ).with_columns(pl.col("h").fill_null(0))  # fmt: skip
    value = pl.min_horizontal(pl.col("h"), pl.lit(k)) / pl.min_horizontal(pl.col("n"), pl.lit(k))
    return float(per_query.select(value.cast(pl.Float64).sum()).item()), per_query.height


def week_rows(frame: pl.DataFrame, answers: WeekAnswers, week: str, k: int) -> list[dict[str, str]]:
    """The rows of one week: every (order, slice) with its AP sum and queries."""
    predictions = {order: order_predictions(frame, order, k) for order in ORDERS[:2]}
    rows = []
    for name in SLICES:
        labels = slice_labels(answers, week, name)
        for order in ORDERS:
            if order == "upper_bound":
                total, queries = upper_bound_sum(frame, labels, k)
            else:
                total, queries = ap_sum(predictions[order], labels, k)
            rows.append(row_of(week, (order, name), (total, queries), k))
    return rows


def row_of(week: str, key: tuple[str, str], sums: tuple[float, int], k: int) -> dict[str, str]:
    """One row of baselines.csv."""
    total, queries = sums
    value = total / queries if queries else float("nan")
    return {"week": week, "order": key[0], "slice": key[1], "queries": str(queries),
            "ap_sum": repr(total), "map_at_k": repr(value), "k": str(k)}  # fmt: skip


def pooled_rows(
    rows: Sequence[Mapping[str, str]], weeks: Sequence[str], k: int
) -> list[dict[str, str]]:
    """The pooled (by query) and weekly-mean rows of every (order, slice) over the weeks."""
    out = []
    for name in SLICES:
        for order in ORDERS:
            mine = [row for row in rows if (row["order"], row["slice"]) == (order, name)
                    and row["week"] in weeks]  # fmt: skip
            total = sum(float(row["ap_sum"]) for row in mine)
            queries = sum(int(row["queries"]) for row in mine)
            out.append(row_of("+".join(weeks), (order, name), (total, queries), k))
            values = [float(row["map_at_k"]) for row in mine]
            mean = {**row_of("weekly_mean", (order, name), (0.0, 0), k),
                    "map_at_k": repr(sum(values) / len(values)) if values else "nan"}  # fmt: skip
            out.append(mean)
    return out
