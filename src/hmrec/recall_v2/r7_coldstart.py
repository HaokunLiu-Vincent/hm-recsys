"""R7 cold-start: new articles for every customer (v2-s2-m0; docs/proposal.md §5.3; torch side).

Pools, from purchase lines strictly before the anchor a:
    fresh    articles whose FIRST sale is in [a - w_new_days, a) (w_new_days 28 or 14);
    relaxed  articles with at least one sale in [a - relaxed_window_days, a) (28).
Scorers, for a customer with history:
    content  the decayed content history of hmrec.recall_v2.content;
    tt_new   the R6 vectors of the week (the dot product of user and item vectors);
    hybrid   (z(content) + z(tt_new)) / 2, each z-scored per query over the articles it
             scores.
A customer without history gets the decayed purchase lines of their age bucket on the
fresh articles of the pool, [a - 7, a) with tau 3; a bucket without purchases gets the
global decayed counts. tt_new and hybrid score a customer without history with the R6
vectors alone (R6's user tower encodes the age bucket).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/r7_coldstart.py). Departures:
  - The pools "unsold_sibling" and "fresh_plus_unsold_sibling" (articles without any prior
    sale) are not ported (the user's instruction of 2026-12-03).
  - The config is hmrec.recall_v2.settings.R7Config; the device is any torch device
    string, and v2 runs on the CPU.
  - Customer fields: the age bucket only.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from hmrec.data.asof import history_window
from hmrec.recall.base import (
    ARTICLE_IDX,
    CUSTOMER_IDX,
    QUERY_ID,
    SCORE,
    TRANSACTION_DAY,
    OutputSpec,
    RecallInputs,
    add_age_days,
)
from hmrec.recall.r1_popularity import AGE_BUCKET, bucket_decayed_scores, global_decayed_scores
from hmrec.recall_v2.content import (
    ContentEmbeddings,
    prepare_content_scores,
    rank_score_panel,
    score_batch_size,
)
from hmrec.recall_v2.settings import R7Config
from hmrec.vectors import UserItemVectors, lookup_rows

R7_SPEC = OutputSpec(channel="r7_coldstart")
IS_FRESH = "is_fresh"
# t_dat_day is int16: this window covers every day the data can hold, so an old first
# sale cannot be mistaken for a launch when the article is bought again later.
ALL_DAYS = 2**16


def marked_pool(inputs: RecallInputs, config: R7Config) -> pl.DataFrame:
    """The pool, one row per article_idx (ascending), with is_fresh (first sale in the window).

    Raises:
        ValueError: For an unknown pool.
    """
    prior = history_window(
        inputs.transactions, inputs.anchor, inputs.day_zero, ALL_DAYS, [ARTICLE_IDX]
    )
    bounds = prior.group_by(ARTICLE_IDX).agg(
        pl.col(TRANSACTION_DAY).min().alias("first_sale"),
        pl.col(TRANSACTION_DAY).max().alias("last_sale"),
    )
    bounds = bounds.with_columns(
        (pl.col("first_sale") >= inputs.anchor_day - config.w_new_days).alias(IS_FRESH)
    )
    if config.pool == "fresh":
        return bounds.filter(IS_FRESH).select(ARTICLE_IDX, IS_FRESH).sort(ARTICLE_IDX)
    if config.pool == "relaxed":
        relaxed = bounds.filter(
            pl.col("last_sale") >= inputs.anchor_day - config.relaxed_window_days
        )
        return relaxed.select(ARTICLE_IDX, IS_FRESH).sort(ARTICLE_IDX)
    raise ValueError(f"unknown R7 pool {config.pool!r}")


def article_pool(inputs: RecallInputs, config: R7Config) -> pl.DataFrame:
    """The articles of R7's pool for one anchor: column article_idx (int32), ascending."""
    return marked_pool(inputs, config).select(ARTICLE_IDX)


def pool_column(pool: pl.DataFrame, table: pl.DataFrame) -> np.ndarray:
    """float32 [pool size]: the table's score of each pool article in pool order (0 if none)."""
    joined = pool.join(table, on=ARTICLE_IDX, how="left", maintain_order="left")
    return joined[SCORE].fill_null(0).cast(pl.Float32).to_numpy()


def velocity_scores(
    inputs: RecallInputs, config: R7Config, pool: pl.DataFrame, buckets: set[str]
) -> dict[str, np.ndarray]:
    """Per age bucket, float32 [pool size]: decayed lines on the pool's fresh articles.

    A bucket's own velocity is kept as it is; articles it did not buy get the global
    velocity scaled below the bucket's smallest positive score, so the global order fills
    in without outranking the bucket. A bucket without purchases gets the global velocity.
    """
    window = history_window(
        inputs.transactions,
        inputs.anchor,
        inputs.day_zero,
        config.no_history_window_days,
        [CUSTOMER_IDX, ARTICLE_IDX],
    )
    fresh_lines = window.join(pool.filter(IS_FRESH), on=ARTICLE_IDX, how="semi")
    history = add_age_days(fresh_lines, inputs.anchor_day)
    by_bucket = bucket_decayed_scores(history, inputs.customers, config.no_history_tau_days)
    global_scores = pool_column(pool, global_decayed_scores(history, config.no_history_tau_days))
    scores: dict[str, np.ndarray] = {}
    for bucket in buckets:
        own = pool_column(pool, by_bucket.filter(pl.col(AGE_BUCKET) == bucket))
        positive = own > 0
        if positive.any():
            # The global counts include the bucket's own lines, so their maximum is > 0.
            scale = own[positive].min() / (2 * global_scores.max())
            scores[bucket] = np.where(positive, own, global_scores * scale)
        else:
            scores[bucket] = global_scores
    return scores


def query_buckets(queries: pl.DataFrame, inputs: RecallInputs) -> np.ndarray:
    """The age bucket of each query's customer, in query order.

    Raises:
        ValueError: If a customer has no age bucket (the unknown age has a bucket of its own).
    """
    buckets = queries.join(
        inputs.customers.select(CUSTOMER_IDX, AGE_BUCKET),
        on=CUSTOMER_IDX,
        how="left",
        validate="m:1",
        maintain_order="left",
    )[AGE_BUCKET]
    if buckets.has_nulls():
        raise ValueError("every R7 query needs a customer age_bucket (the unknown age included)")
    return buckets.to_numpy()


ContentScorer = Callable[[slice], tuple[torch.Tensor, torch.Tensor]]


def content_scorer(
    inputs: RecallInputs,
    queries: pl.DataFrame,
    pool: pl.DataFrame,
    embeddings: ContentEmbeddings,
    config: R7Config,
    device: str,
) -> ContentScorer:
    """Scores [Q, pool] and the pairs they define: content for warm customers, velocity else.

    A customer without history has only the velocity scorer, defined on the fresh
    articles: the returned bool mask [Q, pool] marks those pairs.
    """
    score_warm, has_history = prepare_content_scores(
        inputs, queries, pool, embeddings, config, device
    )
    buckets = query_buckets(queries, inputs)
    cold = ~has_history
    velocity = velocity_scores(inputs, config, pool, set(buckets[cold])) if cold.any() else {}
    fresh = torch.tensor(pool[IS_FRESH].to_numpy(), device=device)

    def score(rows: slice) -> tuple[torch.Tensor, torch.Tensor]:
        result = score_warm(rows)
        cold_rows, bucket_rows = cold[rows], buckets[rows]
        for bucket in set(bucket_rows[cold_rows]):
            selected = np.flatnonzero(cold_rows & (bucket_rows == bucket))
            result[torch.tensor(selected, device=device)] = torch.tensor(
                velocity[bucket], device=device
            )
        eligible = ~torch.tensor(cold_rows, device=device)[:, None] | fresh[None, :]
        return result, eligible

    return score


def tt_scorer(
    queries: pl.DataFrame, pool: pl.DataFrame, vectors: UserItemVectors, device: str
) -> Callable[[slice], torch.Tensor]:
    """Dot products [Q, pool] of the week's R6 vectors.

    Raises:
        ValueError: If a query customer or a pool article has no R6 vector.
    """
    user_rows = lookup_rows(vectors.user_customer_idx, queries[CUSTOMER_IDX].to_numpy())
    item_rows = lookup_rows(vectors.item_article_idx, pool[ARTICLE_IDX].to_numpy())
    if (user_rows < 0).any() or (item_rows < 0).any():
        raise ValueError("R7 needs R6 vectors for every query customer and pool article")
    users = torch.tensor(vectors.user_vectors[user_rows], device=device)
    items = torch.tensor(vectors.item_vectors[item_rows], device=device)
    return lambda rows: users[rows] @ items.T


def standardize(scores: torch.Tensor, eligible: torch.Tensor | None = None) -> torch.Tensor:
    """Per-query z-scores [Q, A] over the eligible entries; a constant query gives zeros.

    z = (s - mean) / std, the population std (no correction) over the eligible entries.
    """
    if eligible is None:
        centered = scores - scores.mean(dim=1, keepdim=True)
        scale = scores.std(dim=1, correction=0, keepdim=True)
    else:
        count = eligible.sum(dim=1, keepdim=True).clamp_min(1)
        mean = scores.masked_fill(~eligible, 0).sum(dim=1, keepdim=True) / count
        centered = (scores - mean).masked_fill(~eligible, 0)
        scale = (centered.square().sum(dim=1, keepdim=True) / count).sqrt()
    return torch.where(scale > 0, centered / scale, torch.zeros_like(scores))


@dataclass(frozen=True)
class R7ColdStartChannel:
    """R7 (see the module docstring).

    Attributes:
        config: Pool, scorer, history and quota.
        embeddings: The article vectors (content and hybrid).
        twotower: The R6 vectors of the week over the whole catalog (tt_new and hybrid).
        query_chunk_size: Queries per dense product at most.
        device: The torch device ("cpu" in v2).
        pair_chunk_size: Optional cap on the elements of a score panel or history gather;
            a batch always holds at least one whole query.
    """

    config: R7Config
    embeddings: ContentEmbeddings | None
    twotower: UserItemVectors | None
    query_chunk_size: int
    device: str
    pair_chunk_size: int | None = None

    def __post_init__(self) -> None:
        """Refuse a missing resource or a chunk size that is not positive."""
        if self.query_chunk_size <= 0 or (
            self.pair_chunk_size is not None and self.pair_chunk_size <= 0
        ):
            raise ValueError("R7 chunk sizes must be positive")
        if self.config.scorer in ("content", "hybrid") and self.embeddings is None:
            raise ValueError("R7 content and hybrid need the article vectors")
        if self.config.scorer in ("tt_new", "hybrid") and self.twotower is None:
            raise ValueError("R7 tt_new and hybrid need the R6 vectors of the week")

    @property
    def output_spec(self) -> OutputSpec:
        """The base columns; ties by ascending article_idx."""
        return R7_SPEC

    def generate(self, queries: pl.DataFrame, inputs: RecallInputs) -> pl.DataFrame:
        """The week's R7 candidates, one row per (query_id, article_idx), ranked per query."""
        return pl.concat(self.generate_batches(queries, inputs))

    def scorers(
        self, ordered: pl.DataFrame, pool: pl.DataFrame, inputs: RecallInputs
    ) -> tuple[ContentScorer | None, Callable[[slice], torch.Tensor] | None]:
        """The content scorer and the R6 scorer the configured scorer needs (else None)."""
        content = None
        tt = None
        if self.embeddings is not None and self.config.scorer in ("content", "hybrid"):
            content = content_scorer(
                inputs, ordered, pool, self.embeddings, self.config, self.device
            )
        if self.twotower is not None and self.config.scorer in ("tt_new", "hybrid"):
            tt = tt_scorer(ordered, pool, self.twotower, self.device)
        return content, tt

    @torch.inference_mode()
    def generate_batches(
        self, queries: pl.DataFrame, inputs: RecallInputs
    ) -> Iterator[pl.DataFrame]:
        """Ranked candidates in batches of whole queries, in ascending query_id.

        An empty week yields one empty batch, so a writer keeps the schema.
        """
        pool = marked_pool(inputs, self.config)
        if queries.is_empty() or pool.is_empty():
            yield R7_SPEC.schema.to_frame()
            return
        ordered = queries.select(QUERY_ID, CUSTOMER_IDX).sort(QUERY_ID)
        if ordered[QUERY_ID].is_duplicated().any():
            raise ValueError("R7 expects one row per query_id")
        content, tt = self.scorers(ordered, pool, inputs)
        size = score_batch_size(
            pool.height,
            self.query_chunk_size,
            self.pair_chunk_size,
            self.embeddings if content is not None else None,
            self.config.history_length,
        )
        ids, articles = ordered[QUERY_ID].to_numpy(), pool[ARTICLE_IDX].to_numpy()
        for start in range(0, ordered.height, size):
            rows = slice(start, start + size)
            scores, eligible = self.batch_scores(rows, content, tt)
            yield rank_score_panel(
                scores, ids[rows], articles, self.config.quota, R7_SPEC, eligible
            )

    def batch_scores(
        self,
        rows: slice,
        content: ContentScorer | None,
        tt: Callable[[slice], torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The scores of one batch and the pairs they define (None: every pair)."""
        if content is not None and tt is not None:
            raw_content, content_mask = content(rows)
            tt_z = standardize(tt(rows))
            blend = (standardize(raw_content, content_mask) + tt_z) / 2
            # A cold customer's content score is the velocity, defined on fresh articles
            # only; elsewhere the hybrid falls back to the R6 z-score.
            return torch.where(content_mask, blend, tt_z), None
        if content is not None:
            return content(rows)
        if tt is not None:
            return tt(rows), None
        raise ValueError(f"unknown R7 scorer {self.config.scorer!r}")
