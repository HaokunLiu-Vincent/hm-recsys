"""The untrained baselines (hmrec.ranking.baselines): MAP@12 by hand, with k = 2.

Two queries of a week. Query 1 (with history): panel rows a=10 (prerank_rank 1, rrf 0.1,
best 5), 11 (rank 2, rrf 0.3, best 1), 12 (rank 3, rrf 0.3, best 2); labels {11, 99}.
Query 2 (no history): rows 20 (rank 1, rrf 0.2), 21 (rank 2, rrf 0.1); labels {21}, a new article.

    prerank top 2: q1 [10, 11]: AP = (1/2) / min(2, 2) = 0.25; q2 [20, 21]: AP = (1/2) / 1 = 0.5
    rrf top 2 (rrf DESC, best ASC): q1 [11, 12]: AP = (1/1) / 2 = 0.5; q2 [20, 21]: 0.5
    upper bound: q1 h = 1: min(1, 2) / min(2, 2) = 0.5; q2 h = 1: 1 / 1 = 1.0
    slices: no_history = query 2 only; new_article = query 2's label 21 only
"""

import polars as pl
import pytest

from hmrec.preranking.answers import WeekAnswers
from hmrec.ranking.baselines import pooled_rows, week_rows
from hmrec.recall_search.measure import WeekLabels


def frame() -> pl.DataFrame:
    return pl.DataFrame({
        "query_id": [1, 1, 1, 2, 2], "article_idx": [10, 11, 12, 20, 21],
        "prerank_rank": [1.0, 2.0, 3.0, 1.0, 2.0], "rrf_score": [0.1, 0.3, 0.3, 0.2, 0.1],
        "best_rank": [5.0, 1.0, 2.0, 1.0, 3.0],
    }, schema_overrides={"query_id": pl.Int32, "article_idx": pl.Int32})  # fmt: skip


def answers() -> WeekAnswers:
    pairs = pl.DataFrame({"query_id": [1, 1, 2], "article_idx": [11, 99, 21]})
    users = pl.DataFrame({"query_id": [1, 2], "user_slice": ["recent_purchase", "no_history"]})
    articles = pairs.with_columns(pl.Series("article_slice", ["established_article",
                                                              "established_article",
                                                              "new_article"]))  # fmt: skip
    return WeekAnswers(labels=WeekLabels.__new__(WeekLabels), pairs=pairs, queries=pairs,
                       user_slices=users, article_slices=articles)  # fmt: skip


def test_the_three_orders_and_two_slices_by_hand() -> None:
    rows = week_rows(frame(), answers(), "V1", 2)
    value = {(row["order"], row["slice"]): float(row["map_at_k"]) for row in rows}
    assert value[("prerank", "all")] == pytest.approx((0.25 + 0.5) / 2)
    assert value[("rrf", "all")] == pytest.approx((0.5 + 0.5) / 2)
    assert value[("upper_bound", "all")] == pytest.approx((0.5 + 1.0) / 2)
    assert value[("prerank", "no_history")] == pytest.approx(0.5)
    assert value[("prerank", "new_article")] == pytest.approx(0.5)
    assert value[("upper_bound", "new_article")] == pytest.approx(1.0)
    pooled = pooled_rows([*rows, *week_rows(frame(), answers(), "V2", 2)], ["V1", "V2"], 2)
    both = {(row["week"], row["order"], row["slice"]): row for row in pooled}
    assert both[("V1+V2", "prerank", "all")]["queries"] == "4"
    assert float(both[("weekly_mean", "rrf", "all")]["map_at_k"]) == pytest.approx(0.5)
