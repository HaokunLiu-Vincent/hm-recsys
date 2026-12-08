"""MAP@12 of a run's scores, part by part (v2-s4-m1; docs/proposal.md §5.11).

m0's measure (hmrec.ranking.baselines), applied to a model's scores: for each query of a part,
the top 12 rows by score DESC, then article_idx ASC (v1's order), and v1's AP@12
(hmrec.eval.metrics: the denominator min(12, |G_q|)). Sums are kept per (point, slice) as
(queries, the sum of AP@12), so that a week's value and the pooled value over the targets are

    MAP@12 = sum of AP@12 / queries

with every query of the week in the denominator of the slice "all" (a query whose panel holds no
positive scores 0). The slices are m0's: no_history (the queries without a purchase before the
anchor) and new_article (each query with a new-article label, against those labels only).

Every target also measures the pre-ranker's order (prerank_rank) with the same parts and labels;
its sums must equal m0's record (baselines_labels.csv of m0's state) within the tolerance: a
check of the labels, the slices and the measure.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.eval.metrics import RANK
from hmrec.preranking.answers import WeekAnswers
from hmrec.ranking.baselines import BASELINE_COLUMNS, ap_sum, order_predictions, slice_labels
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID

ALL = "all"
SCORE = "score"
PRERANK = "prerank"
# (point, slice) -> [queries, the sum of AP@12]; the point of the pre-ranker's check is "prerank".
Sums = dict[tuple[int | str, str], list[float]]


def order_by_score(keys: pl.DataFrame, scores: np.ndarray, k: int) -> pl.DataFrame:
    """The top k rows of each query by score DESC, then article_idx ASC.

    Returns query_id, article_idx and rank (1..k).

    Args:
        keys: The part's query_id and article_idx (rows of whole queries).
        scores: float64 [rows], the model's raw scores of those rows.
        k: The cut (12).
    """
    frame = keys.select(QUERY_ID, ARTICLE_IDX).with_columns(pl.Series(SCORE, scores))
    ordered = frame.sort([QUERY_ID, SCORE, ARTICLE_IDX], descending=[False, True, False])
    ranked = ordered.with_columns(pl.int_range(1, pl.len() + 1).over(QUERY_ID).alias(RANK))
    return ranked.filter(pl.col(RANK) <= k).select(QUERY_ID, ARTICLE_IDX, RANK)


def week_labels(answers: WeekAnswers, week: str, slices: Sequence[str]) -> dict[str, pl.DataFrame]:
    """The week's labels of the slice "all" and of each slice (query_id, fold, article_idx)."""
    return {name: slice_labels(answers, week, name) for name in (ALL, *slices)}


def part_labels(labels: Mapping[str, pl.DataFrame], keys: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Each slice's labels of the part's queries."""
    queries = keys.select(QUERY_ID).unique()
    return {name: frame.join(queries, on=QUERY_ID, how="semi") for name, frame in labels.items()}


def add_sums(
    sums: Sums, point: int | str, predictions: pl.DataFrame, labels: Mapping[str, pl.DataFrame],
    k: int,
) -> None:  # fmt: skip
    """Add one part's AP@12 sums of every slice under the point."""
    for name, frame in labels.items():
        total, queries = ap_sum(predictions, frame, k)
        entry = sums.setdefault((point, name), [0.0, 0.0])
        entry[0] += queries
        entry[1] += total


def add_prerank(sums: Sums, keys: pl.DataFrame, labels: Mapping[str, pl.DataFrame], k: int) -> None:
    """Add one part's sums of the pre-ranker's order (prerank_rank 1..k), under "prerank"."""
    add_sums(sums, PRERANK, order_predictions(keys, PRERANK, k), labels, k)


def check_all_queries(sums: Sums, labels: Mapping[str, pl.DataFrame], point: int | str) -> None:
    """Every query of the week was measured (the parts hold every query's panel).

    Raises:
        ValueError: If the slice "all" counts another number of queries than the week has.
    """
    expected = labels[ALL].select(QUERY_ID).n_unique()
    if int(sums[(point, ALL)][0]) != expected:
        raise ValueError(f"{int(sums[(point, ALL)][0])} queries measured, the week has {expected}")


def prerank_check(sums: Sums, record: Path, week: str, tolerance: float) -> str:
    """The pre-ranker's order against m0's record of the week (baselines_labels.csv).

    Raises:
        ValueError: If a slice's queries differ or its sum differs by more than the tolerance
            (relative).
    """
    rows = {row["slice"]: row for row in read_rows(record, BASELINE_COLUMNS)
            if row["week"] == week and row["order"] == PRERANK}  # fmt: skip
    worst = 0.0
    for (point, name), (queries, total) in sums.items():
        if point != PRERANK:
            continue
        if name not in rows:
            raise ValueError(f"m0's record has no pre-ranker row of {week} {name}")
        theirs = float(rows[name]["ap_sum"])
        difference = abs(total - theirs) / max(abs(theirs), 1e-300)
        if int(queries) != int(rows[name]["queries"]) or difference > tolerance:
            mine = f"({int(queries)}, {total})"
            record_values = f"({rows[name]['queries']}, {theirs})"
            raise ValueError(f"{week} {name}: the pre-ranker's order gives {mine}, m0's record "
                             f"{record_values}")  # fmt: skip
        worst = max(worst, difference)
    return f"{week}: the pre-ranker's order equals m0's record within {worst:.3g}"


def point_sums(sums: Sums) -> dict[tuple[int, str], tuple[int, float]]:
    """The sums of the reading points only (without the pre-ranker's check)."""
    return {(int(point), name): (int(entry[0]), float(entry[1]))
            for (point, name), entry in sums.items() if point != PRERANK}  # fmt: skip
