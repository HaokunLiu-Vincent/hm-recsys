"""The lookups of one week: article values, customer values and the category affinity (v2-s3-m0).

docs/proposal.md §5.7. Everything is computed as of the week's anchor a from the purchase lines
before a only: every line is read through hmrec.features.base.window_lines / lines_before
(hmrec.data.asof), which also fail on a line at or after the anchor.

Where configs/features.yaml defines a feature of the same name, v1's definition is used, by
importing v1's functions (hmrec.features.item, .user, .user_item; v1's code is not modified):

    articles    item_cnt_1w, item_cnt_prev_1w, item_cnt_4w, item_days_since_first_sale,
                item_days_since_last_sale, item_discount_ratio, item_price_mean_4w, and the
                codes product_type_no, section_no, colour_group_code (v1's code table)
                item_momentum_3d is new: R11's selected statistic per article
                (hmrec.recall_v2.r11_trending.cohort_stats, global)
    customers   age, user_cnt_4w, user_cnt_52w, user_days_since_last_purchase (the week's
                query customers)
    affinity    per (customer, product type) and per (customer, section): the 52w lines and
                the decayed count over the history (v1's ui_share_*_52w and ui_decay_*: the
                aggregates of hmrec.features.user_item.history_aggregates; the share is formed
                when it is joined onto the pairs, add_affinity)

Outputs (one folder per week, prerank/{week}/lookups/): articles.parquet (one row per article
of the catalog), customers.parquet (one row per query customer), affinity_ptype.parquet and
affinity_section.parquet (one row per (customer, value) bought), year_lines.parquet (one row per
customer with a 52w line).

This module imports neither torch nor lightgbm, and reads no label.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from hmrec.config import FeaturesConfig
from hmrec.features.base import (
    AGE,
    ARTICLE_IDX,
    CUSTOMER_IDX,
    NAN,
    FoldData,
    as_feature,
    lines_before,
    window_lines,
)
from hmrec.features.categories import FORMAT_VERSION, CategoryCodes, encode_categories
from hmrec.features.item import discount_ratio, four_week_stats, sale_days, weekly_counts
from hmrec.features.user import purchase_stats
from hmrec.features.user_item import article_field_table, history_aggregates
from hmrec.recall_v2.r11_trending import cohort_stats
from hmrec.recall_v2.settings import R11Config, parse_channel_config

CODE_COLUMNS = ("product_type_no", "section_no", "colour_group_code")
ARTICLE_COUNTS = ("item_cnt_1w", "item_cnt_prev_1w", "item_cnt_4w")
ARTICLE_VALUES = (
    "item_days_since_first_sale", "item_days_since_last_sale", "item_discount_ratio",
    "item_price_mean_4w",
)  # fmt: skip
MOMENTUM = "item_momentum_3d"
ARTICLE_COLUMNS = (*ARTICLE_COUNTS, *ARTICLE_VALUES[:2], "item_discount_ratio",
                   "item_price_mean_4w", MOMENTUM, *CODE_COLUMNS)  # fmt: skip
CUSTOMER_COUNTS = ("user_cnt_4w", "user_cnt_52w")
CUSTOMER_COLUMNS = (AGE, *CUSTOMER_COUNTS, "user_days_since_last_purchase")
# Affinity: the category field -> (its share column, its decay column), v1's names.
AFFINITY = {
    "product_type_no": ("ui_share_ptype_52w", "ui_decay_ptype"),
    "section_no": ("ui_share_section_52w", "ui_decay_section"),
}
AFFINITY_FILES = {"product_type_no": "affinity_ptype", "section_no": "affinity_section"}
# The raw value of a field in the affinity tables and on the pairs (the table holds its code).
VALUE_COLUMNS = {"product_type_no": "ptype_value", "section_no": "section_value"}
YEAR_LINES, LINES_52W, DECAY = "year_lines", "lines_52w", "decay"
R11 = "r11_trending"


@dataclass(frozen=True)
class WeekLookups:
    """The lookups of one week (see the module docstring for the grain of each table)."""

    articles: pl.DataFrame
    customers: pl.DataFrame
    affinity: Mapping[str, pl.DataFrame]
    year_lines: pl.DataFrame


def read_category_codes(path: Path) -> CategoryCodes:
    """v1's category code table (artifacts/features/category_codes.json of the inputs).

    Raises:
        ValueError: If the file's format version is not v1's.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{path}: format_version {raw.get('format_version')}, not {FORMAT_VERSION}"
        )
    return CategoryCodes({name: tuple(values) for name, values in raw["codes"].items()})


def r11_config(not_candidates: Mapping[str, Mapping[str, Any]]) -> R11Config:
    """R11's selected configuration from the lock's not_candidates (its quota is not used)."""
    raw = {**not_candidates[R11]["config"], "quota": 1}
    config = parse_channel_config(R11, raw, "the lock's not_candidates r11_trending")
    if not isinstance(config, R11Config):
        raise TypeError(f"{R11} must parse to an R11Config, got {type(config).__name__}")
    return config


def momentum(data: FoldData, config: R11Config) -> pl.DataFrame:
    """item_momentum_3d per article sold in [a - window_days, a): R11's trend, global.

    trend(j) = (count_3(j) / 3) / (count_28(j) / 28 + smooth) * ln(1 + count_3(j))
    (docs/proposal.md §5.3, R11). An article outside the 28-day pool has count_3 = 0, so the
    formula gives 0; it gets 0 when joined (articles_table).
    """
    columns = [CUSTOMER_IDX, ARTICLE_IDX]
    baseline = window_lines(data, config.window_days, columns)
    recent = window_lines(data, config.momentum_days, columns)
    stats = cohort_stats([ARTICLE_IDX], baseline, recent, None, config, config.momentum_days)
    return stats.select(ARTICLE_IDX, pl.col("trend").alias(MOMENTUM))


def articles_table(
    data: FoldData, config: FeaturesConfig, codes: CategoryCodes, r11: R11Config
) -> pl.DataFrame:
    """One row per article of the catalog: article_idx and ARTICLE_COLUMNS (v1's definitions).

    Counts without a line are 0, undefined values NaN (hmrec.features.base.as_feature), and an
    article without a 3-day sale has momentum 0.
    """
    table = encode_categories(data.articles.select(ARTICLE_IDX, *CODE_COLUMNS), CODE_COLUMNS, codes)
    for part in (weekly_counts(data, config), four_week_stats(data, config), sale_days(data),
                 discount_ratio(data, config), momentum(data, r11)):  # fmt: skip
        table = table.join(part, on=ARTICLE_IDX, how="left")
    values = [as_feature(name, count=True) for name in ARTICLE_COUNTS]
    values += [as_feature(name) for name in ARTICLE_VALUES]
    values.append(pl.col(MOMENTUM).cast(pl.Float32).fill_null(0.0))
    return table.with_columns(values).select(ARTICLE_IDX, *ARTICLE_COLUMNS).sort(ARTICLE_IDX)


def customers_table(data: FoldData, config: FeaturesConfig) -> pl.DataFrame:
    """One row per query customer: customer_idx and CUSTOMER_COLUMNS (v1's definitions).

    Raises:
        ValueError: If a query customer is not in the customers table.
    """
    wanted = pl.DataFrame({CUSTOMER_IDX: data.query_customers}, schema={CUSTOMER_IDX: pl.Int32})
    profiles = wanted.join(data.customers.select(CUSTOMER_IDX, AGE), on=CUSTOMER_IDX, how="inner")
    if profiles.height != wanted.height:
        raise ValueError(f"{wanted.height - profiles.height} query customers have no profile")
    table = profiles.join(purchase_stats(data, config), on=CUSTOMER_IDX, how="left")
    values = [as_feature(AGE), as_feature("user_days_since_last_purchase")]
    values += [as_feature(name, count=True) for name in CUSTOMER_COUNTS]
    return table.with_columns(values).select(CUSTOMER_IDX, *CUSTOMER_COLUMNS).sort(CUSTOMER_IDX)


def raw_name(column: str) -> str:
    """v1's temporary name of an article field (hmrec.features.user_item._raw)."""
    return f"__{column}"


def affinity_tables(
    data: FoldData, config: FeaturesConfig
) -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
    """The query customers' category aggregates (v1's ui_share_*_52w and ui_decay_* inputs).

    Returns:
        (field -> one row per (customer_idx, value) bought before a: the field's raw value
        (VALUE_COLUMNS), lines_52w (0 if none in 52w) and decay (float64);
        one row per customer with a 52w line: year_lines).
    """
    customers = data.query_customers
    fields = article_field_table(data.articles)
    history = lines_before(data, [CUSTOMER_IDX, ARTICLE_IDX], customers=customers)
    history = history.join(fields, on=ARTICLE_IDX, how="left")
    _, _, decayed = history_aggregates(history, config.decay_tau_days)
    year = window_lines(data, config.year_days, [CUSTOMER_IDX, ARTICLE_IDX], customers=customers)
    year = year.join(fields, on=ARTICLE_IDX, how="left")
    tables = {}
    for column in AFFINITY:
        counts = year.group_by(CUSTOMER_IDX, raw_name(column)).agg(pl.len().alias(LINES_52W))
        decay = decayed[column].select(
            CUSTOMER_IDX, raw_name(column), pl.col(f"__decay_{column}").alias(DECAY)
        )
        # Every value bought in 52w was bought in the history too, so the decay table holds
        # every key of the counts table.
        joined = decay.join(counts, on=[CUSTOMER_IDX, raw_name(column)], how="left")
        tables[column] = joined.select(
            CUSTOMER_IDX,
            pl.col(raw_name(column)).alias(VALUE_COLUMNS[column]),
            pl.col(LINES_52W).fill_null(0).cast(pl.Int32),
            pl.col(DECAY).cast(pl.Float64),
        ).sort(CUSTOMER_IDX, VALUE_COLUMNS[column])
    lines = year.group_by(CUSTOMER_IDX).agg(pl.len().cast(pl.Int32).alias(YEAR_LINES))
    return tables, lines.sort(CUSTOMER_IDX)


def week_lookups(
    data: FoldData, config: FeaturesConfig, codes: CategoryCodes, r11: R11Config
) -> WeekLookups:
    """Every lookup of the week (see the module docstring)."""
    affinity, year_lines = affinity_tables(data, config)
    return WeekLookups(
        articles=articles_table(data, config, codes, r11),
        customers=customers_table(data, config),
        affinity=affinity,
        year_lines=year_lines,
    )


def article_values(articles: pl.DataFrame) -> pl.DataFrame:
    """One row per article: article_idx and the raw product type and section (VALUE_COLUMNS)."""
    return articles.select(
        ARTICLE_IDX, *[pl.col(field).alias(value) for field, value in VALUE_COLUMNS.items()]
    )


def add_affinity(pairs: pl.DataFrame, lookups: WeekLookups, values: pl.DataFrame) -> pl.DataFrame:
    """Add the four G2 columns to pairs that carry customer_idx and article_idx.

    v1's definitions (hmrec.features.user_item): share = the customer's 52w lines of the
    value / all their 52w lines (NaN without a 52w line, else 0 if none matches); decay = the
    decayed count over the history (0 if none), float32.

    Args:
        pairs: One row per pair; customer_idx, article_idx.
        lookups: The week's lookups.
        values: One row per article with the raw values (article_values).
    """
    joined = pairs.join(values, on=ARTICLE_IDX, how="left", maintain_order="left")
    joined = joined.join(lookups.year_lines, on=CUSTOMER_IDX, how="left", maintain_order="left")
    total = pl.col(YEAR_LINES).cast(pl.Float64)
    for column, (share, decay) in AFFINITY.items():
        table = lookups.affinity[column].rename(
            {LINES_52W: f"__n_{column}", DECAY: f"__d_{column}"}
        )
        keys = [CUSTOMER_IDX, VALUE_COLUMNS[column]]
        joined = joined.join(table, on=keys, how="left", maintain_order="left")
        count = pl.col(f"__n_{column}").fill_null(0).cast(pl.Float64)
        joined = joined.with_columns(
            pl.when(total.is_null() | (total == 0)).then(pl.lit(NAN, dtype=pl.Float64))
            .otherwise(count / total).cast(pl.Float32).alias(share),
            pl.col(f"__d_{column}").fill_null(0.0).cast(pl.Float32).alias(decay),
        )  # fmt: skip
    temporary = [YEAR_LINES, *VALUE_COLUMNS.values()]
    temporary += [name for name in joined.columns if name.startswith("__")]
    return joined.drop(temporary)
