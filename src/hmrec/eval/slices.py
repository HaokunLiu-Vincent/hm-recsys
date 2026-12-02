"""As-of slices of queries and label articles, for the recall diagnosis of v2 (v2-s1-m1).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3, src/hmrec/eval/slices.py:
user_slices_from_recency, user_history_slices, article_freshness_slices), with the same
definitions and boundaries. Two classifications are new here, for the misses of
docs/proposal.md §5 (v2-s1-m1, part C table 5): pool_membership_classes and
history_relation_classes.

Every function reads only purchases strictly before the anchor, through
hmrec.data.asof.history_window: rows on or after the anchor (the label week and later)
cannot change a slice. The label pairs passed in are the answers of the week; this
module classifies them and does not read them itself.

Slices (configs/v2/recall_diagnosis.yaml):
    customers   no_history          no purchase before the anchor
                recent_purchase     last purchase at most N days before the anchor
                                    (yesterday is 1 day; N = 30)
                other               an older last purchase
    articles    zero_prior_sale     the article was never sold before the anchor
                new_article         first sale at most N days before the anchor (N = 28)
                established_article an older first sale
"""

from datetime import date

import polars as pl

from hmrec.config import ActivePoolConfig
from hmrec.data.asof import TRANSACTION_DAY, history_window
from hmrec.data.catalog import build_active_pool, count_purchase_lines
from hmrec.data.day_index import date_to_day_index
from hmrec.data.id_maps import ARTICLE_IDX, CUSTOMER_IDX

QUERY_ID = "query_id"
USER_SLICE = "user_slice"
ARTICLE_SLICE = "article_slice"
POOL_CLASS = "pool_class"
HISTORY_RELATION = "history_relation"
USER_SLICES = ("no_history", "recent_purchase", "other")
ARTICLE_SLICES = ("zero_prior_sale", "new_article", "established_article")
POOL_CLASSES = ("active_pool", "sold_in_window", "not_sold_in_window")
HISTORY_RELATIONS = ("product_bought_before", "product_type_bought_before", "neither")
DAYS = "user_days_since_last_purchase"
PRODUCT_CODE = "product_code"
PRODUCT_TYPE = "product_type_no"
PAIR = [QUERY_ID, ARTICLE_IDX]

# A lookback this long covers every representable int16 day, so the "window" is the
# whole history before the anchor.
ALL_HISTORY_DAYS = 1 << 16


def user_slices_from_recency(days: pl.DataFrame, recent_purchase_days: int) -> pl.DataFrame:
    """Classify each query by its days since the last purchase before the anchor.

    Args:
        days: Columns query_id (int32) and user_days_since_last_purchase (days,
            NaN for no history). Repeated rows of a query must agree.
        recent_purchase_days: Inclusive length of "recent". Yesterday has age 1.

    Returns:
        One row per query_id, sorted by query_id, with its user_slice (str).

    Raises:
        ValueError: If a query has two recencies, or a recency is not NaN or a
            positive whole number of days.
    """
    if recent_purchase_days < 1:
        raise ValueError("recent_purchase_days must be positive")
    # Deduplicate at (query, recency) to detect conflicting rows within a query.
    recency = days.select(QUERY_ID, DAYS).unique()
    if recency[QUERY_ID].has_nulls() or recency[QUERY_ID].is_duplicated().any():
        raise ValueError("expected a single recency for each non-null query_id")
    age = pl.col(DAYS).cast(pl.Float64)
    invalid = (~age.is_finite() | (age < 1) | (age != age.floor())) & ~age.is_nan()
    if recency[DAYS].has_nulls() or recency.filter(invalid).height:
        raise ValueError(f"{DAYS} must be NaN or a positive whole number of days")
    group = (
        pl.when(age.is_nan())
        .then(pl.lit("no_history"))
        .when(age <= recent_purchase_days)
        .then(pl.lit("recent_purchase"))
        .otherwise(pl.lit("other"))
    )
    return recency.select(QUERY_ID, group.alias(USER_SLICE)).sort(QUERY_ID)


def _check_label_pairs(pairs: pl.DataFrame) -> None:
    """Check the denominator is a set of identified (query, article) pairs."""
    if pairs.is_duplicated().any() or any(pairs.null_count().row(0)):
        raise ValueError("expected distinct non-null (query_id, article_idx) label pairs")


def user_history_slices(
    queries: pl.DataFrame,
    transactions: pl.LazyFrame,
    anchor: date,
    day_zero: date,
    recent_purchase_days: int,
) -> pl.DataFrame:
    """Assign user slices from all purchases strictly before one week's anchor.

    Args:
        queries: One row per query_id, with its customer_idx (both int32).
        transactions: One row per purchase line with customer_idx and int16 t_dat_day.
        anchor: First date of the label week (excluded from the history).
        day_zero: Calendar date of t_dat_day zero.
        recent_purchase_days: Length of [anchor - recent_purchase_days, anchor).

    Returns:
        One row per query_id, sorted by query_id, with its user_slice (str).
    """
    if queries[QUERY_ID].is_duplicated().any() or queries[CUSTOMER_IDX].has_nulls():
        raise ValueError("expected one row per query_id with a known customer_idx")
    history = history_window(transactions, anchor, day_zero, ALL_HISTORY_DAYS, [CUSTOMER_IDX])
    anchor_day = date_to_day_index(anchor, day_zero)
    # int32 for the subtraction: two int16 day indexes can be over 32767 days apart.
    recency = (anchor_day - pl.col(TRANSACTION_DAY).max().cast(pl.Int32)).alias(DAYS)
    last = history.group_by(CUSTOMER_IDX).agg(recency)
    days = queries.select(QUERY_ID, CUSTOMER_IDX).join(last, on=CUSTOMER_IDX, how="left")
    return user_slices_from_recency(
        days.with_columns(pl.col(DAYS).cast(pl.Float32).fill_null(float("nan"))),
        recent_purchase_days,
    )


def article_freshness_slices(
    labels: pl.DataFrame,
    transactions: pl.LazyFrame,
    anchor: date,
    day_zero: date,
    new_article_days: int,
) -> pl.DataFrame:
    """Assign each label pair a slice from the article's first sale before the anchor.

    Args:
        labels: Distinct (query_id, article_idx) int32 pairs of one label week.
        transactions: One row per purchase line with article_idx and int16 t_dat_day.
        anchor: First day of the label week, excluded from the history.
        day_zero: Calendar date of t_dat_day zero.
        new_article_days: Length of the new-article window [anchor - N, anchor).

    Returns:
        One row per label pair, sorted by (query_id, article_idx), with article_slice (str).
    """
    if new_article_days < 1:
        raise ValueError("new_article_days must be positive")
    pairs = labels.select(PAIR)
    _check_label_pairs(pairs)
    history = history_window(transactions, anchor, day_zero, ALL_HISTORY_DAYS, [ARTICLE_IDX])
    first_sale = history.group_by(ARTICLE_IDX).agg(pl.col(TRANSACTION_DAY).min())
    start_day = date_to_day_index(anchor, day_zero) - new_article_days
    # Only first-sale days before the anchor reach this comparison; a left join keeps
    # the articles that were never sold (null day).
    group = (
        pl.when(pl.col(TRANSACTION_DAY).is_null())
        .then(pl.lit("zero_prior_sale"))
        .when(pl.col(TRANSACTION_DAY) >= start_day)
        .then(pl.lit("new_article"))
        .otherwise(pl.lit("established_article"))
    )
    return (
        pairs.join(first_sale, on=ARTICLE_IDX, how="left")
        .select(*PAIR, group.alias(ARTICLE_SLICE))
        .sort(PAIR)
    )


def pool_membership_classes(
    labels: pl.DataFrame,
    transactions: pl.LazyFrame,
    anchor: date,
    day_zero: date,
    active_pool: ActivePoolConfig,
    sale_window_days: int,
) -> pl.DataFrame:
    """Classify each label pair by its article's sales just before the anchor.

    active_pool         the article is in v1's active pool A(a): at least
                        min_purchase_lines lines in [anchor - window_days, anchor)
                        (configs/catalog.yaml; hmrec.data.catalog.build_active_pool)
    sold_in_window      not in A(a), but at least one line in
                        [anchor - sale_window_days, anchor)
    not_sold_in_window  neither

    Args:
        labels: Distinct (query_id, article_idx) int32 pairs of one label week.
        transactions: One row per purchase line with article_idx and int16 t_dat_day.
        anchor: First day of the label week, excluded from every window.
        day_zero: Calendar date of t_dat_day zero.
        active_pool: The definition of A(a).
        sale_window_days: The window of "at least one sale".

    Returns:
        One row per label pair, sorted by (query_id, article_idx), with pool_class (str).
    """
    pairs = labels.select(PAIR)
    _check_label_pairs(pairs)
    pool = build_active_pool(transactions, anchor, day_zero, active_pool).select(ARTICLE_IDX)
    window = history_window(transactions, anchor, day_zero, sale_window_days, [ARTICLE_IDX])
    sold = count_purchase_lines(window).select(ARTICLE_IDX)
    classified = pairs.with_columns(
        pl.when(pl.col(ARTICLE_IDX).is_in(pool[ARTICLE_IDX].implode()))
        .then(pl.lit(POOL_CLASSES[0]))
        .when(pl.col(ARTICLE_IDX).is_in(sold[ARTICLE_IDX].implode()))
        .then(pl.lit(POOL_CLASSES[1]))
        .otherwise(pl.lit(POOL_CLASSES[2]))
        .alias(POOL_CLASS)
    )
    return classified.sort(PAIR)


def history_relation_classes(
    labels: pl.DataFrame,
    queries: pl.DataFrame,
    articles: pl.DataFrame,
    transactions: pl.LazyFrame,
    anchor: date,
    day_zero: date,
) -> pl.DataFrame:
    """Classify each label pair by what its customer bought before the anchor.

    product_bought_before       the customer bought an article of the same
                                product_code before (the same article included)
    product_type_bought_before  not that, but an article of the same product_type_no
    neither                     neither

    Args:
        labels: Distinct (query_id, article_idx) int32 pairs of one label week.
        queries: One row per query_id with its customer_idx.
        articles: One row per article: article_idx, product_code, product_type_no.
        transactions: One row per purchase line (customer_idx, article_idx, t_dat_day).
        anchor: First day of the label week, excluded from the history.
        day_zero: Calendar date of t_dat_day zero.

    Returns:
        One row per label pair, sorted by (query_id, article_idx), with history_relation (str).
    """
    pairs = labels.select(PAIR)
    _check_label_pairs(pairs)
    columns = [CUSTOMER_IDX, ARTICLE_IDX]
    history = history_window(transactions, anchor, day_zero, ALL_HISTORY_DAYS, columns)
    kinds = articles.select(ARTICLE_IDX, PRODUCT_CODE, PRODUCT_TYPE)
    label_customers = queries.select(CUSTOMER_IDX).unique()
    bought = (
        history.select(columns)
        .join(label_customers, on=CUSTOMER_IDX, how="semi")
        .join(kinds, on=ARTICLE_IDX, how="inner")
    )
    products = (
        bought.select(CUSTOMER_IDX, PRODUCT_CODE)
        .unique()
        .with_columns(pl.lit(True).alias("same_product"))
    )
    types = (
        bought.select(CUSTOMER_IDX, PRODUCT_TYPE)
        .unique()
        .with_columns(pl.lit(True).alias("same_type"))
    )
    joined = (
        pairs.join(queries.select(QUERY_ID, CUSTOMER_IDX), on=QUERY_ID, how="left")
        .join(kinds, on=ARTICLE_IDX, how="left")
        .join(products, on=[CUSTOMER_IDX, PRODUCT_CODE], how="left")
        .join(types, on=[CUSTOMER_IDX, PRODUCT_TYPE], how="left")
    )
    if joined[CUSTOMER_IDX].has_nulls() or joined[PRODUCT_CODE].has_nulls():
        raise ValueError("every label needs a query with a customer and a known article")
    relation = (
        pl.when(pl.col("same_product").fill_null(False))
        .then(pl.lit(HISTORY_RELATIONS[0]))
        .when(pl.col("same_type").fill_null(False))
        .then(pl.lit(HISTORY_RELATIONS[1]))
        .otherwise(pl.lit(HISTORY_RELATIONS[2]))
    )
    return joined.select(*PAIR, relation.alias(HISTORY_RELATION)).sort(PAIR)
