"""hmrec.preranking.lookups on the tiny fold of feature_example (v2-s3-m0).

- Where configs/features.yaml defines a column of the same name, the lookups equal v1's
  features (hmrec.features.item, .user, .user_item) on every pair of the example.
- No lookup reads data at or after its anchor: the poison lines of feature_example (on the
  anchor day and later) change nothing.
- item_momentum_3d is R11's formula, computed by hand here.
"""

import math
from pathlib import Path

import polars as pl
import pytest
from feature_example import ARTICLES, CONFIG, LINES, POISON, QUERIES, make_fold, make_history

from hmrec.features.base import history_rows
from hmrec.features.categories import build_category_codes
from hmrec.features.item import build_item_table
from hmrec.features.user import build_user_table
from hmrec.features.user_item import add_user_item_features, build_user_item_tables
from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.preranking.lookups import (
    ARTICLE_COLUMNS,
    CUSTOMER_COLUMNS,
    MOMENTUM,
    add_affinity,
    article_values,
    r11_config,
    week_lookups,
)

REPO = Path(__file__).resolve().parents[2]
R11 = r11_config(
    load_recall_lock(REPO / "configs" / "v2" / "recall.lock.yaml").not_candidates or {}
)
PAIRS = [(q, a) for q in (1, 2, 3) for a in (0, 1, 2, 3)]
G2 = ("ui_share_ptype_52w", "ui_decay_ptype", "ui_share_section_52w", "ui_decay_section")


def pairs_frame() -> pl.DataFrame:
    """Every (query, article) of the example with its customer."""
    frame = pl.DataFrame(
        {"query_id": [q for q, _ in PAIRS], "article_idx": [a for _, a in PAIRS]},
        schema={"query_id": pl.Int32, "article_idx": pl.Int32},
    )
    return frame.join(QUERIES, on="query_id", maintain_order="left")


def lookups_rows(lines: list) -> pl.DataFrame:
    """The example's pairs with every lookup column of v2-s3-m0."""
    fold = make_fold(lines)
    codes = build_category_codes(fold.articles, fold.customers)
    lookups = week_lookups(fold, CONFIG, codes, R11)
    rows = pairs_frame().join(lookups.articles, on="article_idx", maintain_order="left")
    rows = rows.join(lookups.customers, on="customer_idx", maintain_order="left")
    return add_affinity(rows, lookups, article_values(fold.articles))


def v1_rows() -> pl.DataFrame:
    """The same pairs with v1's 71 features."""
    fold = make_fold(LINES)
    codes = build_category_codes(fold.articles, fold.customers)
    rows = pairs_frame().join(build_item_table(fold, CONFIG, codes), on="article_idx",
                              maintain_order="left")  # fmt: skip
    rows = rows.join(
        build_user_table(fold, CONFIG, codes), on="customer_idx", maintain_order="left"
    )
    tables = build_user_item_tables(fold, CONFIG, history_rows(make_history(LINES)))
    return add_user_item_features(rows, tables)


def same(left: pl.Series, right: pl.Series) -> bool:
    """Equal values, NaN equal to NaN."""
    return all(
        (math.isnan(a) and math.isnan(b)) if isinstance(a, float) and math.isnan(a) else a == b
        for a, b in zip(left.to_list(), right.to_list(), strict=True)
    )


def test_every_column_v1_defines_equals_v1s_feature() -> None:
    ours, theirs = lookups_rows(LINES), v1_rows()
    shared = [name for name in (*ARTICLE_COLUMNS, *CUSTOMER_COLUMNS, *G2) if name != MOMENTUM]
    for name in shared:
        assert same(ours[name], theirs[name]), name


def test_poison_on_and_after_the_anchor_changes_nothing() -> None:
    assert lookups_rows(LINES + POISON).equals(lookups_rows(LINES))


def test_momentum_is_r11s_formula() -> None:
    # 3-day window [397, 400): article 0 has lines on day 399 (T2, T4): count_3 = 2. Its 4w
    # lines [372, 400): days 395, 399, 399: count_28 = 3. trend = (2 / 3) / (3 / 28 + 1) * ln 3.
    # Article 1: no line in the last 3 days (380, 390): 0. Articles 2, 3: never in 4w: 0.
    fold = make_fold(LINES)
    codes = build_category_codes(fold.articles, fold.customers)
    momentum = week_lookups(fold, CONFIG, codes, R11).articles[MOMENTUM].to_list()
    assert momentum[0] == pytest.approx((2 / 3) / (3 / 28 + 1) * math.log(3), rel=1e-6)
    assert momentum[1:] == [0.0, 0.0, 0.0]


def test_the_articles_table_holds_the_whole_catalog_with_codes() -> None:
    fold = make_fold(LINES)
    codes = build_category_codes(fold.articles, fold.customers)
    articles = week_lookups(fold, CONFIG, codes, R11).articles
    assert articles["article_idx"].to_list() == ARTICLES["article_idx"].to_list()
    # product_type_no 5 -> 1, 7 -> 2; section_no 3 -> 1, 4 -> 2; colour 8 -> 1, 9 -> 2.
    assert articles["product_type_no"].to_list() == [1, 1, 2, 2]
    assert articles["colour_group_code"].to_list() == [2, 1, 2, 2]
    assert articles.schema["product_type_no"] == pl.Int16
