"""Hand-computed slices at an anchor on day 42 (hmrec.eval.slices).

The first four tests are ported from the reference repository (hm_recsys_v2, commit
1de8da3, tests/unit/test_slices.py), adapted to the explicit window arguments here.
Day 42 is the anchor D1_ANCHOR of the fixture: day 12 is exactly 30 days before it and
day 14 exactly 28 days before it.
"""

import polars as pl
import pytest

from conftest import D1_ANCHOR, FIXTURE_DAY_ZERO, make_queries, make_transactions
from hmrec.config import ActivePoolConfig
from hmrec.eval.slices import (
    article_freshness_slices,
    history_relation_classes,
    pool_membership_classes,
    user_history_slices,
    user_slices_from_recency,
)

POOL = ActivePoolConfig(window_days=28, min_purchase_lines=3)


def _pairs(rows: list[tuple[int, int]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"query_id": pl.Int32, "article_idx": pl.Int32}, orient="row")


def _days(values: list[float | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {"query_id": list(range(len(values))), "user_days_since_last_purchase": values},
        schema={"query_id": pl.Int32, "user_days_since_last_purchase": pl.Float32},
    )


def test_history_and_freshness_slices_are_unchanged_by_poison_rows() -> None:
    # Article 10 was bought both before and within the new-item window.
    history = make_transactions([(1, 10, 11), (0, 10, 12), (3, 10, 41), (3, 20, 14)])
    queries = make_queries([(0, 0), (1, 1), (2, 2), (3, 3)])
    labels = _pairs([(2, 30), (1, 10), (0, 20), (3, 10)])
    users = user_history_slices(queries, history.lazy(), D1_ANCHOR, FIXTURE_DAY_ZERO, 30)
    articles = article_freshness_slices(labels, history.lazy(), D1_ANCHOR, FIXTURE_DAY_ZERO, 28)
    # Customer 0: last purchase day 12, 30 days before day 42 -> recent (inclusive).
    # Customer 1: day 11, 31 days -> other. Customer 2: none. Customer 3: day 41 -> recent.
    assert users.rows() == [
        (0, "recent_purchase"),
        (1, "other"),
        (2, "no_history"),
        (3, "recent_purchase"),
    ]
    # Article 20: first sale day 14 = 42 - 28 -> new. Article 10: day 11 -> established.
    assert articles.rows() == [
        (0, 20, "new_article"),
        (1, 10, "established_article"),
        (2, 30, "zero_prior_sale"),
        (3, 10, "established_article"),
    ]
    # Customers 1 and 2 buy on/after the anchor, and article 30 first sells that week.
    poison = make_transactions([(2, 30, 42), (1, 30, 43), (2, 20, 49)])
    after = pl.concat([history, poison]).lazy()
    assert user_history_slices(queries, after, D1_ANCHOR, FIXTURE_DAY_ZERO, 30).equals(users)
    assert article_freshness_slices(labels, after, D1_ANCHOR, FIXTURE_DAY_ZERO, 28).equals(articles)
    # A supplied recency may repeat on several rows of one query.
    days = _days([30.0, 31.0, float("nan"), 1.0])
    assert user_slices_from_recency(pl.concat([days, days]), 30).equals(users)


def test_window_lengths_change_classification_at_the_inclusive_boundary() -> None:
    transactions = make_transactions([(1, 10, 14)]).lazy()
    queries = make_queries([(1, 1)])
    labels = _pairs([(1, 10)])
    # Day 14 is 28 days before day 42: inside a window of 28, outside one of 27.
    users = user_history_slices(queries, transactions, D1_ANCHOR, FIXTURE_DAY_ZERO, 27)
    assert users.item(0, "user_slice") == "other"
    articles = article_freshness_slices(labels, transactions, D1_ANCHOR, FIXTURE_DAY_ZERO, 27)
    assert articles.item(0, "article_slice") == "established_article"


@pytest.mark.parametrize("bad_age", [0.0, -1.0, float("inf"), 0.5, None])
def test_invalid_recency_is_rejected(bad_age: float | None) -> None:
    with pytest.raises(ValueError, match="positive whole number"):
        user_slices_from_recency(_days([bad_age]), 30)


def test_conflicting_recency_and_duplicate_labels_are_rejected() -> None:
    with pytest.raises(ValueError, match="single recency"):
        user_slices_from_recency(pl.concat([_days([1.0]), _days([2.0])]), 30)
    with pytest.raises(ValueError, match="distinct"):
        article_freshness_slices(
            _pairs([(1, 1), (1, 1)]), make_transactions([]).lazy(), D1_ANCHOR, FIXTURE_DAY_ZERO, 28
        )


def test_pool_membership_uses_the_active_pool_and_one_sale_in_the_window() -> None:
    # Article 1: 3 lines in [14, 42) -> in A(a). Article 2: 1 line on day 14 -> sold.
    # Article 3: a line on day 13, one day before the window -> not sold in the window.
    # Article 4: 2 lines, one of them on day 13 -> 1 line inside -> sold.
    history = make_transactions(
        [(0, 1, 20), (1, 1, 30), (2, 1, 41), (0, 2, 14), (0, 3, 13), (1, 4, 13), (1, 4, 40)]
    )
    labels = _pairs([(0, 1), (0, 2), (1, 3), (1, 4)])
    classes = pool_membership_classes(labels, history.lazy(), D1_ANCHOR, FIXTURE_DAY_ZERO, POOL, 28)
    assert classes.rows() == [
        (0, 1, "active_pool"),
        (0, 2, "sold_in_window"),
        (1, 3, "not_sold_in_window"),
        (1, 4, "sold_in_window"),
    ]
    # Sales on and after the anchor (the label week) change nothing.
    poison = make_transactions([(3, 3, 42), (3, 3, 42), (3, 3, 43), (3, 2, 44), (3, 2, 45)])
    after = pl.concat([history, poison]).lazy()
    again = pool_membership_classes(labels, after, D1_ANCHOR, FIXTURE_DAY_ZERO, POOL, 28)
    assert again.equals(classes)


def test_history_relation_looks_at_products_and_types_bought_before_the_anchor() -> None:
    # Articles: 1 and 2 are product 100 (type 7); 3 is product 300 (type 7); 4 is product
    # 400 (type 9). Customer 5 bought article 1 on day 10; customer 6 bought nothing.
    articles = pl.DataFrame(
        {
            "article_idx": [1, 2, 3, 4],
            "product_code": [100, 100, 300, 400],
            "product_type_no": [7, 7, 7, 9],
        },
        schema={"article_idx": pl.Int32, "product_code": pl.Int32, "product_type_no": pl.Int16},
    )
    history = make_transactions([(5, 1, 10)])
    queries = make_queries([(50, 5), (60, 6)])
    labels = _pairs([(50, 1), (50, 2), (50, 3), (50, 4), (60, 1)])
    relations = history_relation_classes(
        labels, queries, articles, history.lazy(), D1_ANCHOR, FIXTURE_DAY_ZERO
    )
    assert relations.rows() == [
        (50, 1, "product_bought_before"),  # the same article
        (50, 2, "product_bought_before"),  # another article of product 100
        (50, 3, "product_type_bought_before"),  # type 7, another product
        (50, 4, "neither"),
        (60, 1, "neither"),
    ]
    # Customer 6 buys article 1 on the anchor day, customer 5 type 9 later: no change.
    poison = make_transactions([(6, 1, 42), (5, 4, 45)])
    after = pl.concat([history, poison]).lazy()
    again = history_relation_classes(labels, queries, articles, after, D1_ANCHOR, FIXTURE_DAY_ZERO)
    assert again.equals(relations)


def test_history_relation_needs_known_queries_and_articles() -> None:
    articles = pl.DataFrame(
        {"article_idx": [1], "product_code": [100], "product_type_no": [7]},
        schema={"article_idx": pl.Int32, "product_code": pl.Int32, "product_type_no": pl.Int16},
    )
    queries = make_queries([(50, 5)])
    with pytest.raises(ValueError, match="known article"):
        history_relation_classes(
            _pairs([(50, 2)]),
            queries,
            articles,
            make_transactions([]).lazy(),
            D1_ANCHOR,
            FIXTURE_DAY_ZERO,
        )
