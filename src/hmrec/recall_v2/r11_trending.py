"""R11 trending: articles sold in the last 28 days, ranked by a short-window signal (v2-s2-m0).

docs/proposal.md §5.3. The pool is every article sold in [a - 28, a). For a short window of
d days (3 for momentum_3d; 7 for accel_7d and price_drop):

    trend(j) = (count_d(j) / d) / (count_28(j) / 28 + smooth) * log(1 + count_d(j));
    drop(j)  = max(0, 1 - median price in the last 7 days / median price in the 28 days
               before them) * log(1 + count_7(j))   (price_drop ranks the drops first,
               then fills with the 7-day trend).

The charts are computed over all buyers (global), per age bucket of the buyers, and per
index group of the articles. A customer's list is filled tier by tier, in the order of the
personalisation:
    index_age_global  the chart of the customer's dominant index group (most purchase
                      lines before the anchor; ties to the lower group), then the age
                      bucket's chart, then the global chart;
    age_global        the age bucket's chart, then the global chart;
    global            the global chart only.
A later tier starts at half the smallest score already taken, so it never outranks an
earlier one; articles of the pool without any short-window sale fill the end with 0.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/r11_trending.py). Departures: the personalisation is a setting (the user's
grid of 2026-12-03; the reference always used index_age_global); the config is
hmrec.recall_v2.settings.R11Config ("signal" is the reference's "mode"). Customer fields:
the age bucket only.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import polars as pl

from hmrec.data.asof import history_window
from hmrec.data.day_index import day_index_to_date
from hmrec.recall.base import (
    ARTICLE_IDX,
    CUSTOMER_IDX,
    QUERY_ID,
    SCORE,
    OutputSpec,
    RecallInputs,
    rank_candidates,
)
from hmrec.recall.r1_popularity import AGE_BUCKET
from hmrec.recall_v2.settings import R11Config

R11_SPEC = OutputSpec(channel="r11_trending")
INDEX_GROUP = "index_group_no"
PRICE = "price"
# Every day the int16 day index can hold: the dominant group uses all prior purchases.
ALL_DAYS = 2**16
type ItemScores = list[tuple[int, float]]


def median_price() -> pl.Expr:
    """The median of the positive finite prices, float64."""
    price = pl.col(PRICE)
    return price.filter(price.is_finite() & (price > 0)).median().cast(pl.Float64)


def cohort_stats(
    keys: list[str],
    baseline: pl.DataFrame,
    recent: pl.DataFrame,
    earlier: pl.DataFrame | None,
    config: R11Config,
    days: int,
) -> pl.DataFrame:
    """The trend (and the drop, given earlier prices) per row of the grain `keys`.

    The grain is the article, or the (age bucket, article) pair.
    """
    counts = baseline.group_by(keys).len(name="count_base")
    aggregations = [pl.len().alias("count_recent")]
    if earlier is not None:
        aggregations.append(median_price().alias("price_recent"))
    stats = counts.join(recent.group_by(keys).agg(aggregations), on=keys, how="left")
    recent_count = pl.col("count_recent").fill_null(0).cast(pl.Float64)
    # (short count / short days) / (baseline count / 28 + smooth) * log(1 + short count)
    rate = (recent_count / days) / (pl.col("count_base") / config.window_days + config.smooth)
    stats = stats.with_columns((rate * recent_count.log1p()).cast(pl.Float32).alias("trend"))
    if earlier is not None:
        reference = earlier.group_by(keys).agg(median_price().alias("price_earlier"))
        stats = stats.join(reference, on=keys, how="left")
        drop = (1 - pl.col("price_recent") / pl.col("price_earlier")).clip(lower_bound=0)
        stats = stats.with_columns(
            (drop * recent_count.log1p()).fill_null(0).cast(pl.Float32).alias("drop")
        )
    return stats


def with_bucket(lines: pl.DataFrame, inputs: RecallInputs) -> pl.DataFrame:
    """The lines with the age bucket of their buyer."""
    return lines.join(inputs.customers.select(CUSTOMER_IDX, AGE_BUCKET), on=CUSTOMER_IDX)


def dominant_groups(queries: pl.DataFrame, inputs: RecallInputs) -> pl.DataFrame:
    """Each query customer's index group with the most lines before the anchor (ties: lower)."""
    users = queries.select(CUSTOMER_IDX).unique()
    lines = inputs.transactions.join(users.lazy(), on=CUSTOMER_IDX, how="semi")
    prior = history_window(
        lines, inputs.anchor, inputs.day_zero, ALL_DAYS, [CUSTOMER_IDX, ARTICLE_IDX]
    )
    groups = prior.join(inputs.articles.select(ARTICLE_IDX, INDEX_GROUP), on=ARTICLE_IDX)
    counts = groups.group_by(CUSTOMER_IDX, INDEX_GROUP).len()
    return (
        counts.sort([CUSTOMER_IDX, "len", INDEX_GROUP], descending=[False, True, False])
        .unique(CUSTOMER_IDX, keep="first")
        .select(CUSTOMER_IDX, INDEX_GROUP)
    )


def chart_lists(
    table: pl.DataFrame, group: str, metric: str, quota: int
) -> dict[object, ItemScores]:
    """Per group, its at most quota articles with metric > 0, by metric DESC, article_idx ASC."""
    ordered = (
        table.filter(pl.col(metric) > 0)
        .select(group, ARTICLE_IDX, metric)
        .sort([group, metric, ARTICLE_IDX], descending=[False, True, False])
    )
    parts = ordered.group_by(group, maintain_order=True).head(quota).partition_by(group)
    return {part[group][0]: part.select(ARTICLE_IDX, metric).rows() for part in parts}


@dataclass(frozen=True)
class Charts:
    """One metric's charts: per index group, per age bucket, and global."""

    index: dict[object, ItemScores]
    age: dict[object, ItemScores]
    overall: ItemScores

    def tiers(self, group: object, bucket: object, personalisation: str) -> list[ItemScores]:
        """The charts a customer's list is filled from, in order."""
        if personalisation == "index_age_global":
            return [self.index.get(group, []), self.age.get(bucket, []), self.overall]
        if personalisation == "age_global":
            return [self.age.get(bucket, []), self.overall]
        if personalisation == "global":
            return [self.overall]
        raise ValueError(f"unknown R11 personalisation {personalisation!r}")


def build_charts(
    global_stats: pl.DataFrame, bucket_stats: pl.DataFrame, metric: str, quota: int
) -> Charts:
    """The charts of one metric."""
    overall = (
        global_stats.filter(pl.col(metric) > 0)
        .sort([metric, ARTICLE_IDX], descending=[True, False])
        .head(quota)
    )
    return Charts(
        chart_lists(global_stats, INDEX_GROUP, metric, quota),
        chart_lists(bucket_stats, AGE_BUCKET, metric, quota),
        overall.select(ARTICLE_IDX, metric).rows(),
    )


def week_charts(inputs: RecallInputs, config: R11Config) -> tuple[list[Charts], list[int]]:
    """The charts of the week (drop first for price_drop), and the zero-trend tail of the pool."""
    days = config.momentum_days if config.signal == "momentum_3d" else config.acceleration_days
    columns = [CUSTOMER_IDX, ARTICLE_IDX]
    # The baseline holds exactly the pool, articles without a recent sale included.
    baseline = history_window(
        inputs.transactions, inputs.anchor, inputs.day_zero, config.window_days, columns
    )
    if config.signal == "price_drop":
        columns.append(PRICE)
    recent = history_window(inputs.transactions, inputs.anchor, inputs.day_zero, days, columns)
    earlier = None
    if config.signal == "price_drop":
        # The 28 days that END where the last `days` days begin: no line is in both.
        end = day_index_to_date(inputs.anchor_day - days, inputs.day_zero)
        earlier = history_window(
            inputs.transactions, end, inputs.day_zero, config.window_days, columns
        )
    global_stats = cohort_stats([ARTICLE_IDX], baseline, recent, earlier, config, days)
    global_stats = global_stats.join(
        inputs.articles.select(ARTICLE_IDX, INDEX_GROUP), on=ARTICLE_IDX
    )
    bucket_stats = cohort_stats(
        [AGE_BUCKET, ARTICLE_IDX],
        with_bucket(baseline, inputs),
        with_bucket(recent, inputs),
        with_bucket(earlier, inputs) if earlier is not None else None,
        config,
        days,
    )
    metrics = ("drop", "trend") if earlier is not None else ("trend",)
    charts = [build_charts(global_stats, bucket_stats, metric, config.quota) for metric in metrics]
    # A pool article without a short-window sale has a global trend of exactly 0.
    tail = global_stats.filter(pl.col("trend") == 0)[ARTICLE_IDX].sort().head(config.quota)
    return charts, tail.to_list()


def segment_list(
    group: int | None,
    bucket: str | None,
    charts: list[Charts],
    tail: list[int],
    config: R11Config,
) -> ItemScores:
    """The list of one (dominant group, age bucket) segment."""
    result: dict[int, float] = {}
    for chart in charts:
        for tier in chart.tiers(group, bucket, config.personalisation):
            available = [(article, score) for article, score in tier if article not in result]
            if not available:
                continue
            # Ratios within a tier are kept; a later tier starts at half the smallest
            # score taken so far, so a fallback never outranks an earlier tier.
            scale = min(result.values()) / (2 * available[0][1]) if result else 1.0
            for article, score in available[: config.quota - len(result)]:
                result[article] = score * scale
            if len(result) == config.quota:
                return list(result.items())
    for article in tail:
        if article not in result:
            result[article] = 0.0
            if len(result) == config.quota:
                break
    return list(result.items())


@dataclass(frozen=True)
class R11TrendingChannel:
    """R11 (see the module docstring).

    Attributes:
        config: Signal, personalisation, windows and quota.
        query_chunk_size: Queries per output batch at most.
    """

    config: R11Config
    query_chunk_size: int

    @property
    def output_spec(self) -> OutputSpec:
        """The base columns; ties by ascending article_idx."""
        return R11_SPEC

    def segments(self, queries: pl.DataFrame, inputs: RecallInputs) -> pl.DataFrame:
        """Each query's (dominant index group, age bucket); nulls where a customer has none."""
        strata = queries.select(QUERY_ID, CUSTOMER_IDX)
        if self.config.personalisation == "index_age_global":
            strata = strata.join(dominant_groups(queries, inputs), on=CUSTOMER_IDX, how="left")
        else:
            strata = strata.with_columns(pl.lit(None, dtype=pl.Int8).alias(INDEX_GROUP))
        return strata.join(
            inputs.customers.select(CUSTOMER_IDX, AGE_BUCKET), on=CUSTOMER_IDX, how="left"
        )

    def generate_batches(
        self, queries: pl.DataFrame, inputs: RecallInputs
    ) -> Iterator[pl.DataFrame]:
        """Ranked candidates in batches of whole queries, in ascending query_id."""
        if self.query_chunk_size <= 0:
            raise ValueError("R11 needs a positive query chunk size")
        if queries.is_empty():
            yield R11_SPEC.schema.to_frame()
            return
        charts, tail = week_charts(inputs, self.config)
        strata = self.segments(queries, inputs)
        # One list per distinct segment, not per query: no query x catalog join.
        segments = strata.select(INDEX_GROUP, AGE_BUCKET).unique().with_row_index("segment")
        rows = []
        for segment, group, bucket in segments.iter_rows():
            for item, score in segment_list(group, bucket, charts, tail, self.config):
                rows.append((segment, item, score))
        scores = pl.DataFrame(
            rows,
            schema={"segment": pl.UInt32, ARTICLE_IDX: pl.Int32, SCORE: pl.Float32},
            orient="row",
        )
        query_segments = (
            strata.join(segments, on=[INDEX_GROUP, AGE_BUCKET], nulls_equal=True)
            .select(QUERY_ID, "segment")
            .sort(QUERY_ID)
        )
        for chunk in query_segments.iter_slices(self.query_chunk_size):
            yield rank_candidates(chunk.join(scores, on="segment"), R11_SPEC, self.config.quota)

    def generate(self, queries: pl.DataFrame, inputs: RecallInputs) -> pl.DataFrame:
        """The week's R11 candidates: at most quota rows per query."""
        return pl.concat(self.generate_batches(queries, inputs))
