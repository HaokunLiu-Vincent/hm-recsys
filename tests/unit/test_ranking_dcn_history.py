"""Tests for phase B's two input paths: the item ID's vocabulary and the histories (v2-s4-m2).

hmrec.ranking.dcn_ids and hmrec.ranking.dcn_history, on small hand-made data. Poison rows: an
article that only the target week's rows hold never enters the vocabulary, and a purchase on or
after a week's anchor (or between a training week's anchor and the target's) never enters that
week's histories. The expected rows are worked out by hand in each test.
"""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from hmrec.data.day_index import date_to_day_index
from hmrec.ranking.dcn_history import (
    WeekHistories,
    positions,
    row_histories,
    table_rows,
    week_histories,
)
from hmrec.ranking.dcn_ids import (
    UNKNOWN_ROW,
    Vocabulary,
    build_vocabulary,
    dropout_rows,
    panel_counts,
)

DAY_ZERO = date(2018, 9, 20)
F1, V1 = date(2020, 7, 1), date(2020, 7, 29)
PADDING = 100


def lines(rows: list[tuple[int, int, date]]) -> pl.LazyFrame:
    """Purchase lines (customer_idx, article_idx, t_dat_day) as the processed table holds them."""
    return pl.DataFrame(
        {
            "customer_idx": [row[0] for row in rows],
            "article_idx": [row[1] for row in rows],
            "t_dat_day": [date_to_day_index(row[2], DAY_ZERO) for row in rows],
        },
        schema={"customer_idx": pl.Int32, "article_idx": pl.Int32, "t_dat_day": pl.Int16},
    ).lazy()


QUERIES = pl.DataFrame({"query_id": [11, 10, 12], "customer_idx": [7, 5, 9]},
                       schema={"query_id": pl.Int32, "customer_idx": pl.Int32})  # fmt: skip
BASE = [
    (5, 30, F1 - timedelta(days=10)),
    (5, 31, F1 - timedelta(days=2)),
    (5, 32, F1 + timedelta(days=3)),  # in F1's week: only V1's history may hold it
    (7, 40, F1 - timedelta(days=1)),
]


def histories(rows: list[tuple[int, int, date]], anchor: date) -> WeekHistories:
    """The three queries' histories of length 3 before the anchor."""
    return week_histories(lines(rows), QUERIES, ("W", anchor, DAY_ZERO), (3, PADDING))


def test_the_vocabulary_and_the_rows() -> None:
    articles = np.array([4, 4, 4, 9, 9, 2, 4, 9, 7], dtype=np.int32)
    vocabulary = build_vocabulary(articles, 3)
    # 4 has four rows and 9 three: their own rows 2 and 3 (ascending article_idx); 2 and 7 have
    # one row each, below the threshold: the unknown row 1.
    assert vocabulary.articles.tolist() == [4, 9] and vocabulary.table_rows == 4
    assert vocabulary.rows_of(np.array([2, 4, 7, 9, 50])).tolist() == [1, 2, 1, 3, 1]
    assert build_vocabulary(articles, 3).sha256() == vocabulary.sha256()
    assert build_vocabulary(articles, 4).sha256() != vocabulary.sha256()


def test_an_article_of_the_target_week_never_enters_the_vocabulary() -> None:
    training = np.array([4, 4, 9, 9], dtype=np.int32)
    vocabulary = build_vocabulary(training, 2)
    # The target week's rows hold article 77 many times; the vocabulary reads the training rows
    # only, so 77 is unknown there, and its panel rows (and positives) count as unknown.
    target = np.array([77] * 10 + [4, 9], dtype=np.int32)
    assert vocabulary.rows_of(target).tolist() == [UNKNOWN_ROW] * 10 + [2, 3]
    positive = np.array([True] + [False] * 9 + [True, False])
    assert panel_counts(vocabulary, target, positive) == (12, 10, 2, 1)


def test_the_dropout_rate_and_its_generator() -> None:
    rows = np.full(100_000, 5, dtype=np.int64)
    first = dropout_rows(rows, np.random.default_rng([42, 1]), 0.1, UNKNOWN_ROW)
    again = dropout_rows(rows, np.random.default_rng([42, 1]), 0.1, UNKNOWN_ROW)
    assert np.array_equal(first, again)  # reproducible with the seed
    assert set(np.unique(first).tolist()) == {1, 5}
    assert abs(float((first == 1).mean()) - 0.1) < 0.005
    with pytest.raises(ValueError, match="dropout"):
        dropout_rows(rows, np.random.default_rng(0), 1.0, UNKNOWN_ROW)


def test_the_histories_end_before_the_weeks_own_anchor() -> None:
    at_f1 = histories(BASE, F1)
    assert at_f1.query_ids.tolist() == [10, 11, 12]  # sorted by query_id
    # Customer 5 (query 10): most recent first, 31 then 30; the F1-week purchase is not there.
    assert at_f1.articles[0].tolist() == [31, 30, PADDING]
    assert at_f1.mask[0].tolist() == [True, True, False]
    assert at_f1.articles[1].tolist() == [40, PADDING, PADDING]
    assert not at_f1.mask[2].any()  # customer 9 never bought
    assert at_f1.stats() == (3, 1, 1.0)
    # V1's anchor: the purchase of F1's week is in V1's history, not in F1's.
    assert histories(BASE, V1).articles[0].tolist() == [32, 31, 30]


def test_a_purchase_on_or_after_the_anchor_changes_nothing() -> None:
    poison = [*BASE, (5, 60, F1), (7, 61, F1 + timedelta(days=1)), (9, 62, F1 + timedelta(days=40))]
    clean, poisoned = histories(BASE, F1), histories(poison, F1)
    assert np.array_equal(clean.articles, poisoned.articles)
    assert np.array_equal(clean.mask, poisoned.mask)


def test_the_table_rows_and_each_rows_history() -> None:
    vocabulary = Vocabulary(np.array([30, 40], dtype=np.int32), 1)
    at_f1, at_v1 = histories(BASE, F1), histories(BASE, V1)
    # Article 30 is row 2, 40 row 3, 31 and 32 are outside the vocabulary: row 1; empty slots 0.
    assert table_rows(at_f1, vocabulary).tolist() == [[1, 2, 0], [3, 0, 0], [0, 0, 0]]
    rows = row_histories(
        [(at_f1, np.array([12, 10, 10], dtype=np.int32)),
         (at_v1, np.array([11], dtype=np.int32))], vocabulary,
    )  # fmt: skip
    # F1's three queries come first (rows 0-2), then V1's (rows 3-5): query 11 of V1 is row 4.
    assert rows.index.tolist() == [2, 0, 0, 4]
    assert rows.rows[4].tolist() == [3, 0, 0] and rows.rows[3].tolist() == [1, 1, 2]
    with pytest.raises(ValueError, match="outside the week's query list"):
        positions(at_f1, np.array([99], dtype=np.int32))


def test_a_customer_with_two_queries_stops_the_histories() -> None:
    twice = pl.DataFrame({"query_id": [1, 2], "customer_idx": [5, 5]},
                         schema={"query_id": pl.Int32, "customer_idx": pl.Int32})  # fmt: skip
    with pytest.raises(ValueError, match="more than one query"):
        week_histories(lines(BASE), twice, ("W", F1, DAY_ZERO), (3, PADDING))
