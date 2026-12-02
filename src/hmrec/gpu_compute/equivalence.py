"""The equivalence of a device's result with the CPU's (v2-s1-m2; the device rule).

Two measures of one channel's candidate list on the same D week:

    recall at a cutoff k   per query: the share of its labels with rank <= k; pooled:
                           the mean over ALL queries of the week (a query without
                           candidates counts 0), summed with math.fsum. The same
                           query-weighted value as recall_depth.csv of v2-s1-m1 and
                           configs/selection_rule.yaml.
    lists that differ      the share of queries whose ordered list (article per rank,
                           up to a cutoff) is not the same in the two files; a query
                           that only one file has counts as different. Reported for
                           scoring, where both lists come from the same vectors.

The rule compares the recall at every cutoff of the channel's depth ladder
(configs/v2/recall_diagnosis.yaml): |recall - recall_cpu| / recall_cpu must be at most
max_relative_difference (configs/v2/gpu_compute.yaml).

This module imports neither torch nor lightgbm.
"""

import math
from collections.abc import Sequence

import numpy as np
import polars as pl

from hmrec.recall.base import ARTICLE_IDX, QUERY_ID

RANK = "rank"
EQUIVALENCE_COLUMNS = (
    "benchmark",
    "fold",
    "channel",
    "arm",
    "reference",
    "cutoff",
    "recall",
    "reference_recall",
    "relative_difference",
    "inside",
    "lists_differ_share",
)


def relative_difference(value: float, reference: float) -> float:
    """|value - reference| / reference; 0 when both are 0, infinite when only the reference is."""
    if reference == 0.0:
        return 0.0 if value == 0.0 else math.inf
    return abs(value - reference) / reference


def check_labels(labels: pl.DataFrame, query_ids: np.ndarray) -> None:
    """Fail unless the labels are distinct pairs and every query of the week has one.

    Raises:
        ValueError: With what is wrong.
    """
    if labels.height != labels.unique([QUERY_ID, ARTICLE_IDX]).height:
        raise ValueError("labels must be distinct (query_id, article_idx) pairs")
    labelled = np.unique(labels[QUERY_ID].to_numpy())
    if not np.array_equal(labelled, np.unique(query_ids)):
        raise ValueError("every query of the week needs a label and every label a query")


def recall_at_cutoffs(
    candidates: pl.DataFrame,
    labels: pl.DataFrame,
    query_ids: np.ndarray,
    cutoffs: Sequence[int],
) -> dict[int, float]:
    """Pooled recall of one channel's list at each cutoff.

    Args:
        candidates: One row per (query, article) of the channel; columns query_id,
            article_idx, rank (1 = best).
        labels: One row per (query, article) bought in the week; distinct.
        query_ids: Every query of the week (int32 [Q]); each has a label.
        cutoffs: The cutoffs, e.g. the channel's depth ladder.

    Returns:
        Cutoff -> pooled recall (float64).
    """
    check_labels(labels, query_ids)
    hits = candidates.select(QUERY_ID, ARTICLE_IDX, RANK).join(
        labels.select(QUERY_ID, ARTICLE_IDX), on=[QUERY_ID, ARTICLE_IDX], how="inner"
    )
    n_labels = labels.group_by(QUERY_ID).agg(pl.len().alias("n_labels"))
    pooled: dict[int, float] = {}
    for cutoff in cutoffs:
        per_query = (
            hits.filter(pl.col(RANK) <= cutoff)
            .group_by(QUERY_ID)
            .agg(pl.len().alias("hits"))
            .join(n_labels, on=QUERY_ID, how="inner")
            .select((pl.col("hits") / pl.col("n_labels")).alias("recall"))
        )
        # Queries without a hit add 0 to the sum; the mean is over every query.
        pooled[cutoff] = math.fsum(per_query["recall"].to_list()) / query_ids.size
    return pooled


def lists_differ_share(arm: pl.DataFrame, reference: pl.DataFrame, cutoff: int) -> float:
    """The share of queries whose ordered list up to `cutoff` differs between two files.

    Args:
        arm: Candidates of the arm; columns query_id, article_idx, rank.
        reference: Candidates of the reference, the same columns.
        cutoff: Ranks 1..cutoff are compared.

    Returns:
        Queries with any difference / queries in either file (0.0 if both are empty).
    """
    left = arm.filter(pl.col(RANK) <= cutoff).select(QUERY_ID, RANK, ARTICLE_IDX)
    right = reference.filter(pl.col(RANK) <= cutoff).select(
        QUERY_ID, RANK, pl.col(ARTICLE_IDX).alias("reference_article")
    )
    joined = left.join(right, on=[QUERY_ID, RANK], how="full", coalesce=True)
    differs = joined.filter(
        pl.col(ARTICLE_IDX).is_null()
        | pl.col("reference_article").is_null()
        | (pl.col(ARTICLE_IDX) != pl.col("reference_article"))
    )
    n_queries = joined[QUERY_ID].n_unique()
    if n_queries == 0:
        return 0.0
    return differs[QUERY_ID].n_unique() / n_queries


def equivalence_rows(
    names: dict[str, str],
    recall: dict[int, float],
    reference_recall: dict[int, float],
    threshold: float,
    lists_differ: float | None,
) -> list[dict[str, str]]:
    """The rows of one comparison, one per cutoff (columns EQUIVALENCE_COLUMNS).

    Args:
        names: benchmark, fold, channel, arm and reference of the comparison.
        recall: Cutoff -> the arm's pooled recall.
        reference_recall: Cutoff -> the reference's pooled recall (same cutoffs).
        threshold: max_relative_difference of the device rule.
        lists_differ: The share of queries whose list differs at the largest
            cutoff (scoring), or None (written "").
    """
    if set(recall) != set(reference_recall):
        raise ValueError("the arm and the reference need the same cutoffs")
    rows = []
    for cutoff in sorted(recall):
        difference = relative_difference(recall[cutoff], reference_recall[cutoff])
        rows.append(
            {
                **{key: names[key] for key in ("benchmark", "fold", "channel", "arm", "reference")},
                "cutoff": str(cutoff),
                "recall": repr(recall[cutoff]),
                "reference_recall": repr(reference_recall[cutoff]),
                "relative_difference": repr(difference),
                "inside": str(difference <= threshold),
                "lists_differ_share": "" if lists_differ is None else repr(lists_differ),
            }
        )
    return rows


def all_inside(rows: Sequence[dict[str, str]]) -> bool:
    """True if every cutoff of a comparison is inside the threshold."""
    return all(row["inside"] == "True" for row in rows)
