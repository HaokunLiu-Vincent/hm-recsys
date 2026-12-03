"""R10 transitions: directed next-purchase edges, or Swing (v2-s2-m0; docs/proposal.md §5.3).

The graph and the query seeds both use the lines of [a - lookback_days, a). A seed is an
article the customer bought in that window; each distinct seed adds its neighbours'
scores once. Seeds may be outside A(a); targets must be in A(a); self edges are excluded.

    directed_next_week  edge i -> j for every purchase of j by the same customer 1 to
                        max_gap_days days after a purchase of i (same-day pairs never
                        count), weighted by exp(-age_j / tau) / log2(2 + distinct
                        articles of the customer) and divided by i's purchase lines;
    channel_directed    the same, plus (boost - 1) times the edges whose seed purchase was
                        in the query seed's sales channel;
    swing               per seed, its (at most swing_max_users) most active buyers, each
                        with at most swing_max_items active targets; for every pair of
                        buyers u, v, each target both bought gets 1 / (alpha + |I_u & I_v|).
Each seed keeps its neighbours_per_seed best targets.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/r10_transition.py, and from its src/hmrec/recall/r4_itemcf.py the sparse
helpers catalog_size, active_pool_mask and score_query_chunk, which this repository's v1 R4
does not have; v1's R4 is not edited). Departures: the config is
hmrec.recall_v2.settings.R10Config ("kind" is the reference's "mode"); the window is a grid
(60, 90, 180 days).

This module imports neither torch nor lightgbm.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from itertools import combinations

import numpy as np
import polars as pl
from scipy import sparse

from hmrec.data.asof import TRANSACTION_DAY, history_window
from hmrec.logging_utils import get_logger
from hmrec.recall.base import (
    ARTICLE_IDX,
    CUSTOMER_IDX,
    QUERY_ID,
    SCORE,
    OutputSpec,
    RecallInputs,
    rank_candidates,
)
from hmrec.recall_v2.settings import R10Config

R10_SPEC = OutputSpec(channel="r10_transition")
SALES_CHANNEL = "sales_channel_id"
SEED_WEIGHT = "seed_weight"
LOGGER = get_logger("recall_v2.r10_transition")
type NeighborRows = Iterator[tuple[np.ndarray, np.ndarray]]


# ---------------------------------------------------------------- sparse helpers


def catalog_size(articles: pl.DataFrame) -> int:
    """The size of the article axis: max(article_idx) + 1 of the catalog.

    Raises:
        ValueError: If the catalog is empty.
    """
    if articles.height == 0:
        raise ValueError("the article catalog is empty")
    max_idx = articles[ARTICLE_IDX].max()
    if not isinstance(max_idx, int):
        raise ValueError(f"article_idx max is {max_idx!r}, expected an int")
    return max_idx + 1


def active_pool_mask(active_pool: pl.DataFrame, n_articles: int) -> np.ndarray:
    """The mask of A(a): bool [n_articles], True for its articles."""
    mask = np.zeros(n_articles, dtype=bool)
    mask[active_pool[ARTICLE_IDX].to_numpy()] = True
    return mask


def score_query_chunk(
    query_seeds: pl.DataFrame, similarity: sparse.csr_array, n_articles: int
) -> pl.DataFrame:
    """S(q, j) = sum over the query's distinct seeds i of seed_weight * s(i -> j).

    One sparse product: seed weights [n_queries, n_articles] @ similarity [n_articles,
    n_articles]. Returns one row per (query_id, article_idx) with S > 0 (score float64).
    """
    query_ids, query_rows = np.unique(query_seeds[QUERY_ID].to_numpy(), return_inverse=True)
    seeds = sparse.csr_array(
        (query_seeds[SEED_WEIGHT].to_numpy(), (query_rows, query_seeds[ARTICLE_IDX].to_numpy())),
        shape=(query_ids.size, n_articles),
    )
    seeds.sort_indices()
    scores = sparse.coo_array(seeds @ similarity)
    return pl.DataFrame(
        {QUERY_ID: query_ids[scores.row], ARTICLE_IDX: scores.col, SCORE: scores.data},
        schema={QUERY_ID: pl.Int32, ARTICLE_IDX: pl.Int32, SCORE: pl.Float64},
    )


# ---------------------------------------------------------------- directed edges


@dataclass(frozen=True)
class Timeline:
    """Purchase lines with compact ids for distinct (customer, day) slots.

    Attributes:
        items, channels: article_idx and sales channel of each line.
        slots: The (customer, day) slot of each line (index into keys).
        keys: The distinct slot keys, customer * 2**16 + day, ascending.
        slot_users: The customer of each slot.
        active: bool [n_articles]: A(a).
        frequencies: Purchase lines per article in the window.
        weights: float32 per line: exp(-age / tau) / log2(2 + distinct articles of the customer).
    """

    items: np.ndarray
    channels: np.ndarray
    slots: np.ndarray
    keys: np.ndarray
    slot_users: np.ndarray
    active: np.ndarray
    frequencies: np.ndarray
    weights: np.ndarray

    @classmethod
    def from_lines(
        cls, lines: pl.DataFrame, anchor_day: int, active: np.ndarray, tau: float
    ) -> "Timeline":
        """Build the timeline of the window's lines."""
        users = lines[CUSTOMER_IDX].to_numpy()
        items = lines[ARTICLE_IDX].to_numpy()
        days = lines[TRANSACTION_DAY].to_numpy().astype(np.int32)
        # A customer's int16 days lie in an interval of their own; the lookup below also
        # checks the owner, so subtracting a gap cannot reach another customer's slot.
        slot_keys = users.astype(np.int64) * (1 << 16) + days
        keys, first, slots = np.unique(slot_keys, return_index=True, return_inverse=True)
        activity = lines.group_by(CUSTOMER_IDX).agg(pl.col(ARTICLE_IDX).n_unique().alias("degree"))
        degrees = np.zeros(int(users.max()) + 1, dtype=np.int32)
        degrees[activity[CUSTOMER_IDX].to_numpy()] = activity["degree"].to_numpy()
        # weight of a target line = exp(-target_age / tau) / log2(2 + distinct articles of u)
        weights = np.exp(-(anchor_day - days) / tau) / np.log2(2.0 + degrees[users])
        return cls(
            items,
            lines[SALES_CHANNEL].to_numpy(),
            slots.astype(np.int32),
            keys,
            users[first],
            active,
            np.bincount(items, minlength=len(active)),
            weights.astype(np.float32),
        )

    def factors(
        self, gap_days: int, channel: int | None
    ) -> tuple[sparse.csr_array, sparse.csr_array]:
        """The graph as two factors through the (customer, seed day) slots.

        left [n_articles, slots]: seed i at slot s, divided by i's purchase lines;
        future [slots, n_articles]: at slot (u, d), the weights of u's purchases at
        d + 1 .. d + gap_days. The graph is left @ future, without listing line pairs.
        """
        source = (
            np.ones(len(self.items), dtype=bool) if channel is None else self.channels == channel
        )
        seeds = self.items[source]
        normalized = (1.0 / self.frequencies[seeds]).astype(np.float32)
        shape = (len(self.active), len(self.keys))
        left = sparse.csr_array((normalized, (seeds, self.slots[source])), shape=shape)
        dest = source & self.active[self.items]
        targets, weights = self.items[dest], self.weights[dest]
        dest_slots = self.slots[dest]
        keys, owners = self.keys[dest_slots], self.slot_users[dest_slots]
        future = sparse.csr_array(shape[::-1], dtype=np.float32)
        for lag in range(1, gap_days + 1):
            # keys - lag is below the slot's own key, which is in self.keys: in range.
            earlier = np.searchsorted(self.keys, keys - lag).astype(np.int32)
            matches = (self.keys[earlier] == keys - lag) & (self.slot_users[earlier] == owners)
            added = sparse.csr_array(
                (weights[matches], (earlier[matches], targets[matches])), shape=shape[::-1]
            )
            future = future + added
        return left, future


def directed_rows(
    seeds: np.ndarray,
    base: tuple[sparse.csr_array, sparse.csr_array],
    matching: tuple[sparse.csr_array, sparse.csr_array] | None,
    boost: float,
) -> NeighborRows:
    """Each seed's target articles and scores (base, plus the boosted same-channel edges)."""
    rows = base[0][seeds] @ base[1]
    if matching is not None:
        rows = rows + np.float32(boost - 1) * (matching[0][seeds] @ matching[1])
    for row in range(len(seeds)):
        start, end = rows.indptr[row : row + 2]
        yield rows.indices[start:end], rows.data[start:end]


# ---------------------------------------------------------------- Swing


@dataclass(frozen=True)
class Swing:
    """Who bought what in the window, as sparse 0/1 baskets.

    Attributes:
        by_user: [customers, articles]: every distinct (customer, article) of the window,
            inactive articles included (the exact intersection |I_u & I_v|).
        by_seed: The same, by column.
        targets: [customers, articles]: each customer's at most swing_max_items active
            articles, by line count, then last purchase day, then article_idx.
        degree: Distinct articles per customer.
        config: The R10 settings.
    """

    by_user: sparse.csr_array
    by_seed: sparse.csc_array
    targets: sparse.csr_array
    degree: np.ndarray
    config: R10Config

    @classmethod
    def from_lines(cls, lines: pl.DataFrame, active: np.ndarray, config: R10Config) -> "Swing":
        """Build the baskets of the window's lines."""
        counts = lines.group_by(CUSTOMER_IDX, ARTICLE_IDX).agg(
            pl.len().alias("count"), pl.col(TRANSACTION_DAY).max().alias("last_day")
        )
        users, items = counts[CUSTOMER_IDX].to_numpy(), counts[ARTICLE_IDX].to_numpy()
        shape = (int(users.max()) + 1, len(active))
        by_user = sparse.csr_array((np.ones(len(items), dtype=bool), (users, items)), shape=shape)
        candidates = (
            counts.filter(pl.Series(active[items]))
            .sort(
                [CUSTOMER_IDX, "count", "last_day", ARTICLE_IDX],
                descending=[False, True, True, False],
            )
            .filter(pl.int_range(pl.len()).over(CUSTOMER_IDX) < config.swing_max_items)
        )
        users, items = candidates[CUSTOMER_IDX].to_numpy(), candidates[ARTICLE_IDX].to_numpy()
        targets = sparse.csr_array((np.ones(len(items), dtype=bool), (users, items)), shape=shape)
        return cls(by_user, by_user.tocsc(), targets, np.diff(by_user.indptr), config)

    def baskets(self, seed: int) -> list[tuple[set[int], set[int]]]:
        """(full basket, eligible targets without the seed) of the seed's most active buyers."""
        start, end = self.by_seed.indptr[seed : seed + 2]
        users = self.by_seed.indices[start:end]
        # The seed's most active buyers; a lower customer_idx breaks ties.
        order = np.lexsort((users, -self.degree[users]))[: self.config.swing_max_users]
        baskets = []
        for user in users[order]:
            start, end = self.by_user.indptr[user : user + 2]
            full = set(self.by_user.indices[start:end].tolist())
            start, end = self.targets.indptr[user : user + 2]
            eligible = set(self.targets.indices[start:end].tolist())
            eligible.discard(seed)
            if eligible:
                baskets.append((full, eligible))
        return baskets

    def rows(self, seeds: np.ndarray) -> NeighborRows:
        """Each seed's targets and Swing scores."""
        for seed in seeds:
            scores: dict[int, float] = {}
            for (left, left_targets), (right, right_targets) in combinations(
                self.baskets(int(seed)), 2
            ):
                shared = left_targets & right_targets
                if shared:
                    # Swing: each unordered buyer pair adds 1 / (alpha + |I_u & I_v|) to
                    # every target both bought.
                    weight = 1.0 / (self.config.swing_alpha + len(left & right))
                    for article in shared:
                        scores[article] = scores.get(article, 0.0) + weight
            yield np.fromiter(scores.keys(), np.int32), np.fromiter(scores.values(), np.float32)


# ---------------------------------------------------------------- graph and seeds


def neighbor_graph(
    seeds: np.ndarray,
    n_articles: int,
    chunk_size: int,
    quota: int,
    rows_for: Callable[[np.ndarray], NeighborRows],
) -> sparse.csr_array:
    """[n_articles, n_articles]: each seed's at most `quota` best targets (no self edge)."""
    counts = np.zeros(n_articles, dtype=np.int32)
    columns, values = [], []
    for start in range(0, len(seeds), chunk_size):
        batch = seeds[start : start + chunk_size]
        for seed, (items, scores) in zip(batch, rows_for(batch), strict=True):
            keep = (items != seed) & (scores > 0)
            targets, kept = items[keep], scores[keep]
            # The same total order as the final ranking: score DESC, article_idx ASC.
            order = np.lexsort((targets, -kept))[:quota]
            counts[seed] = len(order)
            columns.append(targets[order])
            values.append(kept[order])
    indptr = np.r_[np.int32(0), np.cumsum(counts, dtype=np.int32)]
    data = np.concatenate(values) if values else np.zeros(0, dtype=np.float32)
    indices = np.concatenate(columns) if columns else np.zeros(0, dtype=np.int32)
    graph = sparse.csr_array((data, indices, indptr), shape=(n_articles, n_articles))
    graph.sort_indices()
    return graph


def query_seeds(queries: pl.DataFrame, lines: pl.DataFrame) -> pl.DataFrame:
    """One row per (query_id, seed article) with the seed's sales channel and weight 1.

    A seed's channel is that of its last purchase; on a day with both channels the lower
    channel id is taken.
    """
    history = lines.join(queries.select(CUSTOMER_IDX), on=CUSTOMER_IDX, how="semi")
    seeds = history.sort([TRANSACTION_DAY, SALES_CHANNEL], descending=[True, False]).unique(
        [CUSTOMER_IDX, ARTICLE_IDX], keep="first"
    )
    return (
        queries.select(QUERY_ID, CUSTOMER_IDX)
        .join(seeds, on=CUSTOMER_IDX)
        .select(
            QUERY_ID, ARTICLE_IDX, SALES_CHANNEL, pl.lit(1.0, dtype=pl.Float32).alias(SEED_WEIGHT)
        )
        .sort(QUERY_ID, ARTICLE_IDX)
    )


@dataclass(frozen=True)
class TransitionChannel:
    """R10 (see the module docstring).

    Attributes:
        config: Kind, window, graph settings and quota.
        item_chunk_size: Seeds per sparse product at most.
        query_chunk_size: Queries per output batch at most.
        pair_chunk_size: Cells of a seed x target or query x target product at most.
    """

    config: R10Config
    item_chunk_size: int
    query_chunk_size: int
    pair_chunk_size: int

    def __post_init__(self) -> None:
        """Refuse a chunk size that is not positive."""
        if min(self.item_chunk_size, self.query_chunk_size, self.pair_chunk_size) < 1:
            raise ValueError("R10 chunk sizes must be positive")

    @property
    def output_spec(self) -> OutputSpec:
        """The base columns; ties by ascending article_idx."""
        return R10_SPEC

    def graphs(
        self,
        lines: pl.DataFrame,
        seeds: pl.DataFrame,
        active: np.ndarray,
        anchor_day: int,
        item_chunk: int,
    ) -> dict[int, sparse.csr_array]:
        """One neighbour graph per seed sales channel (one graph for Swing)."""
        config = self.config
        graph_args = len(active), item_chunk, config.neighbors_per_seed
        if config.kind == "swing":
            swing = Swing.from_lines(lines, active, config)
            items = seeds[ARTICLE_IDX].unique().sort().to_numpy()
            return {0: neighbor_graph(items, *graph_args, swing.rows)}
        timeline = Timeline.from_lines(lines, anchor_day, active, config.decay_tau_days)
        base = timeline.factors(config.max_gap_days, None)
        graphs = {}
        for channel in seeds[SALES_CHANNEL].unique().sort().to_list():
            matching = (
                timeline.factors(config.max_gap_days, channel)
                if config.kind == "channel_directed"
                else None
            )
            items = (
                seeds.filter(pl.col(SALES_CHANNEL) == channel)[ARTICLE_IDX]
                .unique()
                .sort()
                .to_numpy()
            )
            rows = partial(
                directed_rows, base=base, matching=matching, boost=config.same_channel_boost
            )
            graphs[channel] = neighbor_graph(items, *graph_args, rows)
        return graphs

    def window_lines(self, inputs: RecallInputs) -> pl.DataFrame:
        """The lines of [a - lookback_days, a), in a fixed order, with a sales channel column."""
        columns = [CUSTOMER_IDX, ARTICLE_IDX]
        conditioned = self.config.kind == "channel_directed"
        if conditioned:
            columns.append(SALES_CHANNEL)
        lines = history_window(
            inputs.transactions, inputs.anchor, inputs.day_zero, self.config.lookback_days, columns
        )
        if not conditioned:
            lines = lines.with_columns(pl.lit(0, dtype=pl.Int8).alias(SALES_CHANNEL))
        # A fixed order keeps the float32 sparse sums the same when the file is
        # reordered or poison rows are added after the anchor.
        return lines.sort(CUSTOMER_IDX, TRANSACTION_DAY, ARTICLE_IDX, SALES_CHANNEL)

    def generate_batches(
        self, queries: pl.DataFrame, inputs: RecallInputs
    ) -> Iterator[pl.DataFrame]:
        """Ranked candidates in batches of whole queries; a query without a seed has none."""
        lines = self.window_lines(inputs)
        seeds = query_seeds(queries, lines)
        if seeds.is_empty() or inputs.active_pool.is_empty():
            yield R10_SPEC.schema.to_frame()
            return
        n_articles = catalog_size(inputs.articles)
        active = active_pool_mask(inputs.active_pool, n_articles)
        # Bound even a dense product by the pair budget.
        rows_per_product = max(1, self.pair_chunk_size // int(active.sum()))
        LOGGER.info(
            "R10 %s: %d lines, %d distinct seeds",
            self.config.kind,
            len(lines),
            seeds[ARTICLE_IDX].n_unique(),
        )
        item_chunk = min(self.item_chunk_size, rows_per_product)
        graphs = self.graphs(lines, seeds, active, inputs.anchor_day, item_chunk)
        del lines
        seed_queries = seeds[QUERY_ID].to_numpy()
        for chunk in queries.sort(QUERY_ID).iter_slices(
            min(self.query_chunk_size, rows_per_product)
        ):
            low = int(np.searchsorted(seed_queries, chunk[QUERY_ID][0], side="left"))
            high = int(np.searchsorted(seed_queries, chunk[QUERY_ID][-1], side="right"))
            subset = seeds.slice(low, high - low)
            parts = [
                score_query_chunk(
                    subset.filter(pl.col(SALES_CHANNEL) == channel), graph, n_articles
                )
                for channel, graph in graphs.items()
            ]
            scored = pl.concat(parts)
            if len(parts) > 1:
                scored = scored.group_by(QUERY_ID, ARTICLE_IDX).agg(pl.col(SCORE).sum())
            yield rank_candidates(scored, R10_SPEC, self.config.quota)

    def generate(self, queries: pl.DataFrame, inputs: RecallInputs) -> pl.DataFrame:
        """The week's R10 candidates: at most quota rows per query."""
        return pl.concat(self.generate_batches(queries, inputs))
