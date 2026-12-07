"""F3: R8's and R10's own scores of the panel's pairs (v2-s4-m0; docs/proposal.md §5.10).

configs/v2/ranking_columns.yaml (group f3; the user's decision 5 of 2026-12-07 and answer 2 of
2026-12-08). Each channel runs with its selected configuration (configs/v2/recall_selected.yaml)
at the week's anchor over the week's queries, by its own code, and gives the score of a pair
WITHOUT its quota's cut. The channels add no pair.

    r8_pair_score   R8 (hmrec.recall_v2.r8_category_pop): prepare_week once for the week's
                    queries, then for a pair (u, j) the channel's own float32 product
                    affinity(u, g(j)) * pop(j) (the hierarchical mix and the price kernel as in
                    WeekScores.score, when the configuration has them).
                    NaN  where R8 does not score the article (not in A(a), or no line in its
                         popularity window), and for a customer without any line in the
                         affinity window (the affinity is 0 / 0)
                    0    where the customer has lines in the window but none of the article's
                         group
    r10_pair_score  R10 (hmrec.recall_v2.r10_transition): the window's lines, the query seeds and
                    the graphs once for the week (TransitionChannel.graphs, as generate_batches
                    builds them), then for each chunk of queries the channel's sparse product
                    score_query_chunk per seed channel, summed over the channels (float64, then
                    float32 as the channel's output).
                    NaN  where S(u, j) is not positive: no seed, or no seed has j among its kept
                         targets (an article outside A(a) included)

The pair scores of a chunk equal the channel's ranked output where it returns the pair
(checked on the first part of every week, and in tests/unit/test_ranking_f3.py).

This module imports neither torch nor lightgbm, and reads no label.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import sparse

from hmrec.recall.base import ARTICLE_IDX, CUSTOMER_IDX, QUERY_ID, SCORE, RecallInputs
from hmrec.recall_v2.r8_category_pop import WeekScores, prepare_week
from hmrec.recall_v2.r10_transition import (
    SALES_CHANNEL,
    TransitionChannel,
    active_pool_mask,
    catalog_size,
    query_seeds,
    score_query_chunk,
)
from hmrec.recall_v2.settings import R8Config

R8_PAIR_SCORE, R10_PAIR_SCORE = "r8_pair_score", "r10_pair_score"
NAN32 = np.float32(np.nan)


@dataclass(frozen=True)
class R8Week:
    """R8 prepared for a week: its WeekScores and whether each customer has affinity lines."""

    scores: WeekScores
    config: R8Config
    has_lines: np.ndarray


def prepare_r8(queries: pl.DataFrame, inputs: RecallInputs, config: R8Config) -> R8Week:
    """R8's week for the week's queries (query_id, customer_idx)."""
    prepared = prepare_week(queries, inputs, config)
    # A customer's affinities sum to 1 over the groups (each line weighs exp(-age / tau) > 0),
    # so a row of zeros is a customer without any line in the window.
    has_lines = prepared.levels[0].affinity.sum(axis=1) > 0
    return R8Week(prepared, config, has_lines)


def r8_pair_scores(week: R8Week, customers: np.ndarray, articles: np.ndarray) -> np.ndarray:
    """float32 [P]: R8's score of each pair (see the module docstring).

    Args:
        week: R8 prepared for the week.
        customers: int [P]: each pair's customer (a query customer of the week).
        articles: int [P]: each pair's article.

    Raises:
        ValueError: If a customer is not one of the week's query customers.
    """
    prepared = week.scores
    user_rows = np.searchsorted(prepared.users, customers)
    inside = user_rows < prepared.users.size
    if not inside.all() or (prepared.users[user_rows] != customers).any():
        raise ValueError("a pair's customer is not one of the week's query customers")
    item_rows = np.searchsorted(prepared.items, articles)
    item_rows = np.minimum(item_rows, max(prepared.items.size - 1, 0))
    scored = (prepared.items.size > 0) & (prepared.items[item_rows] == articles)
    out = np.full(articles.size, NAN32, dtype=np.float32)
    keep = scored & week.has_lines[user_rows]
    rows, items = user_rows[keep], item_rows[keep]
    level = prepared.levels[0]
    values = level.affinity[rows, level.item_groups[items]] * level.popularity[items]
    if len(prepared.levels) == 2:
        weight = week.config.index_group_weight
        other = prepared.levels[1]
        second = other.affinity[rows, other.item_groups[items]] * other.popularity[items]
        values = weight * values + (1 - weight) * second
    if prepared.user_price is not None and prepared.item_price is not None:
        distance = np.log(prepared.item_price[items]) - np.log(prepared.user_price[rows])
        distance = np.nan_to_num(distance / week.config.price_log_sigma, nan=0.0)
        values = values * np.exp(-0.5 * np.square(distance))
    out[keep] = values.astype(np.float32)
    return out


@dataclass(frozen=True)
class R10Week:
    """R10 prepared for a week: the query seeds, the graphs per seed channel, the catalog."""

    seeds: pl.DataFrame
    graphs: dict[int, sparse.csr_array]
    n_articles: int
    rows_per_product: int


def prepare_r10(queries: pl.DataFrame, inputs: RecallInputs, channel: TransitionChannel) -> R10Week:
    """R10's week for the week's queries, built as the channel's generate_batches builds it."""
    lines = channel.window_lines(inputs)
    seeds = query_seeds(queries, lines)
    n_articles = catalog_size(inputs.articles)
    active = active_pool_mask(inputs.active_pool, n_articles)
    rows_per_product = max(1, channel.pair_chunk_size // max(int(active.sum()), 1))
    if seeds.is_empty():
        return R10Week(seeds, {}, n_articles, rows_per_product)
    item_chunk = min(channel.item_chunk_size, rows_per_product)
    graphs = channel.graphs(lines, seeds, active, inputs.anchor_day, item_chunk)
    return R10Week(seeds, graphs, n_articles, rows_per_product)


def r10_scores(week: R10Week, query_ids: np.ndarray) -> pl.DataFrame:
    """R10's S(q, j) > 0 of the given queries: query_id, article_idx, score (float32).

    The queries are scored in chunks of the channel's size (its pair budget); each seed
    channel's product is summed over the channels as the channel sums them.
    """
    wanted = np.unique(query_ids)
    seeds = week.seeds.filter(pl.col(QUERY_ID).is_in(wanted.tolist()))
    parts = []
    for start in range(0, wanted.size, week.rows_per_product):
        chunk = wanted[start : start + week.rows_per_product]
        subset = seeds.filter(pl.col(QUERY_ID).is_in(chunk.tolist()))
        if subset.is_empty():
            continue
        scored = [score_query_chunk(subset.filter(pl.col(SALES_CHANNEL) == channel), graph,
                                    week.n_articles)
                  for channel, graph in week.graphs.items()]  # fmt: skip
        joined = pl.concat(scored)
        if len(scored) > 1:
            joined = joined.group_by(QUERY_ID, ARTICLE_IDX).agg(pl.col(SCORE).sum())
        parts.append(joined.filter(pl.col(SCORE) > 0))
    schema = {QUERY_ID: pl.Int32, ARTICLE_IDX: pl.Int32, SCORE: pl.Float32}
    if not parts:
        return pl.DataFrame(schema=schema)
    return pl.concat(parts).select(
        pl.col(QUERY_ID).cast(pl.Int32), pl.col(ARTICLE_IDX).cast(pl.Int32),
        pl.col(SCORE).cast(pl.Float32),
    )  # fmt: skip


def r10_pair_scores(week: R10Week, pairs: pl.DataFrame) -> np.ndarray:
    """float32 [P]: R10's score of each pair (query_id, article_idx); NaN where S is not > 0."""
    scores = r10_scores(week, pairs[QUERY_ID].to_numpy())
    joined = pairs.select(QUERY_ID, ARTICLE_IDX).join(
        scores, on=[QUERY_ID, ARTICLE_IDX], how="left", maintain_order="left"
    )
    return joined[SCORE].fill_null(NAN32).to_numpy().astype(np.float32)


def with_f3(pairs: pl.DataFrame, r8: R8Week, r10: R10Week) -> pl.DataFrame:
    """The pairs (query_id, article_idx, customer_idx) with the two F3 columns added."""
    r8_values = r8_pair_scores(r8, pairs[CUSTOMER_IDX].to_numpy(), pairs[ARTICLE_IDX].to_numpy())
    return pairs.with_columns(
        pl.Series(R8_PAIR_SCORE, r8_values, dtype=pl.Float32),
        pl.Series(R10_PAIR_SCORE, r10_pair_scores(r10, pairs), dtype=pl.Float32),
    )


def channel_agreement(
    pairs: pl.DataFrame, values: np.ndarray, channel_rows: pl.DataFrame
) -> tuple[int, int]:
    """(pairs the channel returns, of them those whose pair score differs from its score).

    Args:
        pairs: The panel's pairs (query_id, article_idx).
        values: float32 [P]: their pair scores.
        channel_rows: The channel's own ranked output for the same queries (query_id,
            article_idx, score).
    """
    mine = pairs.select(QUERY_ID, ARTICLE_IDX).with_columns(pl.Series("__mine", values))
    joined = mine.join(channel_rows.select(QUERY_ID, ARTICLE_IDX, SCORE),
                       on=[QUERY_ID, ARTICLE_IDX], how="inner")  # fmt: skip
    theirs = joined[SCORE].cast(pl.Float32).to_numpy()
    differs = int(np.count_nonzero(joined["__mine"].to_numpy() != theirs))
    return joined.height, differs
