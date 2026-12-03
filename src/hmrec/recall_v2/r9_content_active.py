"""R9 active content: the content history over the whole active pool (v2-s2-m0; torch side).

docs/proposal.md §5.3. The scorer of hmrec.recall_v2.content (the decayed history of the
last L purchases before the anchor, the weighted image and text cosine) over every
article of A(a), old ones included. A customer without history gets no rows.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/r9_content_active.py). Departures:
  - The pool is A(a) only: the grid of 2026-12-03 varies the weights (0.5/0.5, 0.7/0.3) and
    the decay (7, 30 days), not the pool; the reference's three fixed variants (one of them
    on the relaxed pool) are replaced by that grid.
  - The config is hmrec.recall_v2.settings.R9Config; the device is any torch device
    string, and v2 runs on the CPU.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import polars as pl
import torch

from hmrec.recall.base import ARTICLE_IDX, CUSTOMER_IDX, QUERY_ID, OutputSpec, RecallInputs
from hmrec.recall_v2.content import (
    ContentEmbeddings,
    prepare_content_scores,
    rank_score_panel,
    score_batch_size,
)
from hmrec.recall_v2.settings import R9Config

R9_SPEC = OutputSpec(channel="r9_content_active")


@dataclass(frozen=True)
class R9ContentActiveChannel:
    """R9 (see the module docstring).

    Attributes:
        config: Weights, decay, history length and quota.
        embeddings: The article vectors.
        query_chunk_size: Queries per batch at most.
        device: The torch device ("cpu" in v2).
        pair_chunk_size: Optional cap on the elements of a score panel or history gather.
    """

    config: R9Config
    embeddings: ContentEmbeddings
    query_chunk_size: int
    device: str
    pair_chunk_size: int | None = None

    def __post_init__(self) -> None:
        """Refuse a chunk size that is not positive."""
        if self.query_chunk_size <= 0 or (
            self.pair_chunk_size is not None and self.pair_chunk_size <= 0
        ):
            raise ValueError("R9 chunk sizes must be positive")

    @property
    def output_spec(self) -> OutputSpec:
        """The base columns; ties by ascending article_idx."""
        return R9_SPEC

    def generate(self, queries: pl.DataFrame, inputs: RecallInputs) -> pl.DataFrame:
        """The week's R9 candidates, one row per (query_id, article_idx), ranked per query."""
        return pl.concat(self.generate_batches(queries, inputs))

    @torch.inference_mode()
    def generate_batches(
        self, queries: pl.DataFrame, inputs: RecallInputs
    ) -> Iterator[pl.DataFrame]:
        """Ranked candidates in batches of whole queries, in ascending query_id.

        Queries are int32 query_id and customer_idx. A batch without a customer with
        history is empty; an empty week yields one empty batch.
        """
        pool = inputs.active_pool
        if queries.is_empty() or pool.is_empty():
            yield R9_SPEC.schema.to_frame()
            return
        pool = pool.select(ARTICLE_IDX).sort(ARTICLE_IDX)
        ordered = queries.select(QUERY_ID, CUSTOMER_IDX).sort(QUERY_ID)
        if ordered[QUERY_ID].is_duplicated().any():
            raise ValueError("R9 expects one row per query_id")
        score, has_history = prepare_content_scores(
            inputs, ordered, pool, self.embeddings, self.config, self.device
        )
        size = score_batch_size(
            pool.height,
            self.query_chunk_size,
            self.pair_chunk_size,
            self.embeddings,
            self.config.history_length,
        )
        ids, articles = ordered[QUERY_ID].to_numpy(), pool[ARTICLE_IDX].to_numpy()
        for start in range(0, ordered.height, size):
            rows = slice(start, start + size)
            warm = has_history[rows]
            if not warm.any():
                yield R9_SPEC.schema.to_frame()
                continue
            eligible = torch.tensor(warm, device=self.device)[:, None]
            yield rank_score_panel(
                score(rows), ids[rows], articles, self.config.quota, R9_SPEC, eligible
            )
