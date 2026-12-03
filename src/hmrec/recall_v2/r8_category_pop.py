"""R8 category popularity: taxonomy affinity x within-group popularity (v2-s2-m0).

docs/proposal.md §5.3. For a customer u and an active article j of taxonomy group g(j):

    affinity(u, g) = sum over u's lines in g of exp(-age / tau_h), divided by the sum over
                     all of u's lines, in [a - history_days, a);
    pop(j)         = sum of exp(-age / tau_p) over j's lines in [a - pop_days, a),
                     divided by the same sum over the group g(j)  (a share within g);
    score(u, j)    = affinity(u, g(j)) * pop(j).

The hierarchical taxonomy mixes two levels, w * score_index_group + (1 - w) * score_product_type
(w = index_group_weight), and with the price kernel multiplies by
exp(-0.5 * ((log p_j - log p_u) / sigma)^2), p the median of the positive prices strictly
before the anchor (a missing median gives a factor of 1). Articles are those of A(a) with a
recent sale; a customer without lines in the window gets no rows.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/r8_category_pop.py). Departures:
  - The config is hmrec.recall_v2.settings.R8Config: the reference's mode
    "hierarchical_price" is the taxonomy "hierarchical" with price_kernel true; the
    hierarchical taxonomy WITHOUT the kernel is new (the user's ablation of 2026-12-03).
  - The affinity window and its decay are a grid (90, 180, 365 days, tau a third of the
    window); the reference fixed 180 days with tau 60, which is the same rule.
  - department_no comes from the added input of the article departments
    (hmrec.recall_v2.inputs), not from the raw article CSV.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import polars as pl

from hmrec.data.asof import history_window
from hmrec.recall.base import (
    ARTICLE_IDX,
    CUSTOMER_IDX,
    QUERY_ID,
    SCORE,
    OutputSpec,
    RecallInputs,
    add_age_days,
    decay_weight_expr,
    rank_candidates,
)
from hmrec.recall.r1_popularity import global_decayed_scores
from hmrec.recall_v2.settings import R8Config

R8_SPEC = OutputSpec(channel="r8_category_pop")
PRICE = "price"
# Every day the int16 day index can hold: the price medians use all prior prices.
ALL_DAYS = 2**16


@dataclass(frozen=True)
class Taxonomy:
    """One taxonomy level of a week's queries.

    Attributes:
        affinity: float32 [distinct query customers, groups].
        item_groups: int [eligible articles]: the column of each article's group.
        popularity: float32 [eligible articles]: the article's share within its group.
    """

    affinity: np.ndarray
    item_groups: np.ndarray
    popularity: np.ndarray

    def scores(self, user_rows: np.ndarray) -> np.ndarray:
        """float32 [len(user_rows), eligible articles]: affinity x within-group popularity."""
        return self.affinity[user_rows[:, None], self.item_groups[None, :]] * self.popularity


def build_taxonomy(
    column: str, history: pl.DataFrame, items: pl.DataFrame, users: np.ndarray, tau: float
) -> Taxonomy:
    """The affinity and popularity of one taxonomy column.

    Args:
        column: The article column of the groups.
        history: The query customers' lines in the window, with age_days and the column.
        items: The eligible articles with their recent score and the column.
        users: The distinct query customers, ascending.
        tau: The decay of the affinity.
    """
    # Each purchase line, repeats included, adds exp(-age / tau); the sums are then
    # normalised within the customer, so a customer's affinities sum to 1.
    weights = history.group_by(CUSTOMER_IDX, column).agg(decay_weight_expr(tau).sum().alias("w"))
    weights = weights.with_columns(pl.col("w") / pl.col("w").sum().over(CUSTOMER_IDX))
    # The groups the customers bought are kept even without a recent active article.
    groups = np.union1d(items[column].to_numpy(), weights[column].to_numpy())
    affinity = np.zeros((len(users), len(groups)), dtype=np.float32)
    rows = np.searchsorted(users, weights[CUSTOMER_IDX].to_numpy())
    cols = np.searchsorted(groups, weights[column].to_numpy())
    affinity[rows, cols] = weights["w"].to_numpy()
    item_groups = np.searchsorted(groups, items[column].to_numpy())
    share = items.select((pl.col(SCORE) / pl.col(SCORE).sum().over(column)).cast(pl.Float32))
    return Taxonomy(affinity, item_groups, share.to_series().to_numpy())


def price_medians(inputs: RecallInputs, key: str, ids: pl.DataFrame) -> np.ndarray:
    """The median positive finite price of each id before the anchor.

    Returns:
        float [len(ids)] in the order of ids; NaN for an id without such a price.
    """
    selected = inputs.transactions.join(ids.lazy(), on=key, how="semi")
    history = history_window(selected, inputs.anchor, inputs.day_zero, ALL_DAYS, [key, PRICE])
    medians = (
        history.filter(pl.col(PRICE).is_finite() & (pl.col(PRICE) > 0))
        .group_by(key)
        .agg(pl.col(PRICE).median())
    )
    return ids.join(medians, on=key, how="left", maintain_order="left")[PRICE].to_numpy()


@dataclass(frozen=True)
class WeekScores:
    """Everything needed to score the week's queries.

    Attributes:
        users: The distinct query customers, ascending.
        items: The eligible articles, ascending.
        levels: One Taxonomy per article column of the config.
        user_price, item_price: The price medians, or None without the price kernel.
    """

    users: np.ndarray
    items: np.ndarray
    levels: list[Taxonomy]
    user_price: np.ndarray | None
    item_price: np.ndarray | None

    def score(self, chunk: pl.DataFrame, config: R8Config) -> pl.DataFrame:
        """The ranked candidates of a chunk of queries (scores > 0 only)."""
        rows = np.searchsorted(self.users, chunk[CUSTOMER_IDX].to_numpy())
        scores = self.levels[0].scores(rows)
        if len(self.levels) == 2:
            weight = config.index_group_weight
            scores = weight * scores + (1 - weight) * self.levels[1].scores(rows)
        if self.user_price is not None and self.item_price is not None:
            # A Gaussian on the log price ratio; a missing median gives distance 0.
            distance = np.log(self.item_price) - np.log(self.user_price[rows, None])
            distance = np.nan_to_num(distance / config.price_log_sigma, nan=0.0)
            scores *= np.exp(-0.5 * np.square(distance))
        # Every exact tie at the cutoff is kept; rank_candidates cuts by article_idx.
        k = min(config.quota, len(self.items))
        threshold = np.partition(scores, -k, axis=1)[:, -k, None]
        query_rows, item_rows = np.nonzero((scores > 0) & (scores >= threshold))
        candidates = pl.DataFrame(
            {
                QUERY_ID: chunk[QUERY_ID].to_numpy()[query_rows],
                ARTICLE_IDX: self.items[item_rows],
                SCORE: scores[query_rows, item_rows],
            }
        )
        return rank_candidates(candidates, R8_SPEC, config.quota)


def prepare_week(queries: pl.DataFrame, inputs: RecallInputs, config: R8Config) -> WeekScores:
    """The affinities, popularity and prices of one week.

    Raises:
        ValueError: If an article has no group in a taxonomy column.
    """
    users = queries.select(CUSTOMER_IDX).unique().sort(CUSTOMER_IDX)
    columns = config.article_columns
    articles = inputs.articles.select(ARTICLE_IDX, *columns)
    if any(articles[name].has_nulls() for name in columns):
        raise ValueError(f"R8 needs a group of {columns} for every catalog article")
    query_lines = inputs.transactions.join(users.lazy(), on=CUSTOMER_IDX, how="semi")
    prior = history_window(
        query_lines,
        inputs.anchor,
        inputs.day_zero,
        config.history_days,
        [CUSTOMER_IDX, ARTICLE_IDX],
    )
    history = add_age_days(prior, inputs.anchor_day).join(articles, on=ARTICLE_IDX)
    recent = history_window(
        inputs.transactions, inputs.anchor, inputs.day_zero, config.pop_days, [ARTICLE_IDX]
    )
    popularity = global_decayed_scores(add_age_days(recent, inputs.anchor_day), config.pop_tau_days)
    # An article without a recent sale has score 0 in every taxonomy: it is left out.
    items = (
        popularity.join(inputs.active_pool, on=ARTICLE_IDX, how="semi")
        .join(articles, on=ARTICLE_IDX)
        .sort(ARTICLE_IDX)
    )
    user_ids = users[CUSTOMER_IDX].to_numpy()
    tau = config.history_tau_days
    levels = [build_taxonomy(column, history, items, user_ids, tau) for column in columns]
    user_price = item_price = None
    if config.price_kernel:
        user_price = price_medians(inputs, CUSTOMER_IDX, users)
        item_price = price_medians(inputs, ARTICLE_IDX, items.select(ARTICLE_IDX))
    return WeekScores(user_ids, items[ARTICLE_IDX].to_numpy(), levels, user_price, item_price)


@dataclass(frozen=True)
class R8CategoryPopChannel:
    """R8 (see the module docstring).

    Attributes:
        config: Taxonomy, windows, price kernel and quota.
        query_chunk_size: Queries per batch at most.
        pair_chunk_size: (query, article) cells per score panel at most.
    """

    config: R8Config
    query_chunk_size: int
    pair_chunk_size: int

    @property
    def output_spec(self) -> OutputSpec:
        """The base columns; ties by ascending article_idx."""
        return R8_SPEC

    def generate_batches(
        self, queries: pl.DataFrame, inputs: RecallInputs
    ) -> Iterator[pl.DataFrame]:
        """Ranked candidates in batches of whole queries, in ascending query_id."""
        if min(self.query_chunk_size, self.pair_chunk_size) < 1:
            raise ValueError("R8 needs positive query and pair chunk sizes")
        if queries.is_empty():
            yield R8_SPEC.schema.to_frame()
            return
        prepared = prepare_week(queries, inputs, self.config)
        if not len(prepared.items):
            yield R8_SPEC.schema.to_frame()
            return
        # Several float32 panels exist at once with the price kernel: bound their cells.
        size = min(self.query_chunk_size, max(1, self.pair_chunk_size // len(prepared.items)))
        for chunk in queries.sort(QUERY_ID).iter_slices(size):
            yield prepared.score(chunk, self.config)

    def generate(self, queries: pl.DataFrame, inputs: RecallInputs) -> pl.DataFrame:
        """The week's R8 candidates: at most quota rows per query."""
        return pl.concat(self.generate_batches(queries, inputs))
