"""The content history encoder and dense scoring shared by R7 and R9 (v2-s2-m0; torch side).

A customer's content vector in one modality (CLIP image, 512 dimensions; MiniLM text, 384) is
the decayed mean of the unit vectors of their last L purchases before the anchor
(hmrec.recall_v2.histories):

    u = normalize( sum_l exp(-(anchor - day_l) / tau) * v(article_l) ),

and the score of an article j is the weighted cosine

    s(u, j) = w_image * cos(u_image, v_image(j)) + w_text * cos(u_text, v_text(j))

where the customer and j both have an image, and the text cosine alone otherwise. A
purchase without an image vector does not enter the image history. The ablation "text
only" is the weights 0/1; "image only" is the weights 1/0, which keeps the text cosine for
a pair without both images (the fallback of the definition). The vectors are the
precomputed ones of the processed data (docs/v1/proposal.md §2.1: CLIP ViT-B/32 and
all-MiniLM-L6-v2, made outside this project), aligned by article_idx.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3, src/hmrec/recall/content.py).
Departures: the configs are this package's (R7Config, R9Config); the device is any torch
device string (v2 runs on the CPU, docs/decisions.md 2026-12-03, decision 7); the loader of
the four arrays is here.

Shapes: Q queries of a batch, A articles of the pool, L history slots, D a modality's width.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as functional

from hmrec.config import EmbeddingConfig
from hmrec.recall.base import (
    ARTICLE_IDX,
    CUSTOMER_IDX,
    QUERY_ID,
    SCORE,
    OutputSpec,
    RecallInputs,
    rank_candidates,
)
from hmrec.recall_v2.histories import recent_purchase_history_days
from hmrec.recall_v2.settings import R7Config, R9Config


@dataclass(frozen=True)
class ContentEmbeddings:
    """Article vectors aligned by article_idx: row i is article i.

    Attributes:
        image: float32 [n_articles, 512]; zeros where an article has no image.
        text: float32 [n_articles, 384]; every article has a text vector.
        image_mask: bool [n_articles]; True where the article has an image vector.
    """

    image: np.ndarray
    text: np.ndarray
    image_mask: np.ndarray

    def __post_init__(self) -> None:
        """Check the dtypes and that the three arrays have one row per article."""
        for matrix in (self.image, self.text):
            if matrix.ndim != 2 or matrix.dtype != np.float32:
                raise ValueError("content image and text must be float32 matrices")
        n_articles = self.image.shape[0]
        if self.text.shape[0] != n_articles or self.image_mask.shape != (n_articles,):
            raise ValueError("content image, text and image_mask need one row per article")
        if self.image_mask.dtype != np.bool_:
            raise ValueError("content image_mask must be boolean")


def load_content_embeddings(
    image_file: Path,
    text_file: Path,
    image_mask_file: Path,
    widths: EmbeddingConfig,
    n_articles: int,
) -> ContentEmbeddings:
    """Read the three arrays (memory-mapped) and check their widths and row count.

    Raises:
        ValueError: If a shape is not [n_articles, width] or [n_articles].
    """
    embeddings = ContentEmbeddings(
        np.load(image_file, mmap_mode="r"),
        np.load(text_file, mmap_mode="r"),
        np.load(image_mask_file, mmap_mode="r"),
    )
    if embeddings.image.shape != (n_articles, widths.image_dim):
        raise ValueError(f"image vectors {embeddings.image.shape}, expected ({n_articles}, 512)")
    if embeddings.text.shape != (n_articles, widths.text_dim):
        raise ValueError(f"text vectors {embeddings.text.shape}, expected ({n_articles}, 384)")
    return embeddings


def content_scores(
    user_image: torch.Tensor,
    user_text: torch.Tensor,
    item_image: torch.Tensor,
    item_text: torch.Tensor,
    user_has_image: torch.Tensor,
    item_has_image: torch.Tensor,
    image_weight: float,
    text_weight: float,
) -> torch.Tensor:
    """float32 [Q, A]: the weighted cosine where both have an image, the text cosine otherwise.

    Rows of the four matrices are unit vectors; the masks are bool [Q] and [A].
    """
    text = user_text @ item_text.T
    image = user_image @ item_image.T
    return torch.where(
        user_has_image[:, None] & item_has_image[None, :],
        image_weight * image + text_weight * text,
        text,
    )


def normalized_history(
    articles: torch.Tensor, days: torch.Tensor, usable: torch.Tensor, tau: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """A unit vector float32 [Q, D] per query, and bool [Q]: whether any slot was usable.

    Args:
        articles: Unit vectors [Q, L, D] of the last L purchases.
        days: int32 [Q, L], each strictly before the anchor.
        usable: bool [Q, L]: filled slots with this modality.
        tau: Time constant of the decay in days.
    """
    # The common factor exp(-(anchor - last_day) / tau) cancels in the normalisation, so
    # the ages are taken from the last usable day: an old history cannot underflow.
    last_day = days.masked_fill(~usable, torch.iinfo(days.dtype).min).amax(dim=1, keepdim=True)
    exponent = (days - last_day).masked_fill(~usable, 0).float() / tau
    weights = exponent.exp() * usable
    summed = (articles * weights[:, :, None]).sum(dim=1)
    return functional.normalize(summed, dim=1), summed.norm(dim=1) > 0


def prepare_content_scores(
    inputs: RecallInputs,
    queries: pl.DataFrame,
    pool: pl.DataFrame,
    embeddings: ContentEmbeddings,
    config: R7Config | R9Config,
    device: str,
) -> tuple[Callable[[slice], torch.Tensor], np.ndarray]:
    """A scorer of query slices, and bool [n_queries]: whether a customer has history.

    Args:
        inputs: One week; purchases strictly before the anchor are read.
        queries: One row per query_id, in the order the slices refer to; customer_idx int32.
        pool: The eligible articles, article_idx ascending.
        embeddings: The article vectors.
        config: The history length, decay and the two weights.
        device: The torch device of the products.

    Returns:
        (score: slice of query rows -> float32 [Q, pool size], has_history bool [n_queries]).
    """
    customers = queries[CUSTOMER_IDX].to_numpy()
    n_articles = embeddings.text.shape[0]
    history, days, filled = recent_purchase_history_days(
        inputs.transactions,
        customers,
        inputs.anchor,
        inputs.day_zero,
        config.history_length,
        n_articles,
    )
    # Padding points at a real row for the gather; its weight is removed by `filled`.
    slots = np.where(filled, history, 0)
    image = functional.normalize(torch.tensor(np.asarray(embeddings.image), device=device), dim=1)
    text = functional.normalize(torch.tensor(np.asarray(embeddings.text), device=device), dim=1)
    image_mask = torch.tensor(np.asarray(embeddings.image_mask), device=device)
    item_rows = torch.tensor(pool[ARTICLE_IDX].to_numpy(), device=device).long()
    pool_image, pool_text = image[item_rows], text[item_rows]
    pool_has_image = image_mask[item_rows]

    def score(rows: slice) -> torch.Tensor:
        indices = torch.tensor(slots[rows], device=device).long()
        mask = torch.tensor(filled[rows], device=device)
        day = torch.tensor(days[rows], device=device)
        user_image, has_image = normalized_history(
            image[indices], day, mask & image_mask[indices], config.decay_tau_days
        )
        user_text, _ = normalized_history(text[indices], day, mask, config.decay_tau_days)
        return content_scores(
            user_image,
            user_text,
            pool_image,
            pool_text,
            has_image,
            pool_has_image,
            config.image_weight,
            config.text_weight,
        )

    return score, filled.any(axis=1)


def rank_score_panel(
    scores: torch.Tensor,
    query_ids: np.ndarray,
    articles: np.ndarray,
    quota: int,
    spec: OutputSpec,
    eligible: torch.Tensor | None = None,
) -> pl.DataFrame:
    """Rank a float32 [Q, A] panel whose columns are articles in ascending article_idx.

    Only the pairs `eligible` (bool [Q, A] or broadcastable; None: all) are kept. Exact
    ties at the cutoff are cut by ascending article_idx, the order of rank_candidates.

    Raises:
        ValueError: If a score is not finite.
    """
    values = scores.cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"{spec.channel} produced a score that is not finite")
    allowed = None if eligible is None else np.broadcast_to(eligible.cpu().numpy(), values.shape)
    if allowed is not None:
        values = np.where(allowed, values, -np.inf)
    k = min(quota, len(articles))
    threshold = np.partition(values, len(articles) - k, axis=1)[:, len(articles) - k, None]
    better = values > threshold
    tied = values == threshold
    # The columns are sorted by article_idx: take only the first equal scores needed.
    remaining = k - better.sum(axis=1, keepdims=True)
    keep = better | (tied & (np.cumsum(tied, axis=1, dtype=np.int32) <= remaining))
    if allowed is not None:
        keep &= allowed
    users, items = np.nonzero(keep)
    table = pl.DataFrame(
        {QUERY_ID: query_ids[users], ARTICLE_IDX: articles[items], SCORE: values[users, items]},
        schema={QUERY_ID: pl.Int32, ARTICLE_IDX: pl.Int32, SCORE: pl.Float32},
    )
    return rank_candidates(table, spec, quota)


def score_batch_size(
    pool_size: int,
    query_chunk_size: int,
    pair_chunk_size: int | None,
    embeddings: ContentEmbeddings | None,
    history_length: int,
) -> int:
    """Queries per batch: bounds the score panel [Q, A] and the history gather [Q, L, D].

    Raises:
        ValueError: If a chunk size is not positive.
    """
    if query_chunk_size <= 0 or (pair_chunk_size is not None and pair_chunk_size <= 0):
        raise ValueError("dense score chunk sizes must be positive")
    if pair_chunk_size is None:
        return query_chunk_size
    elements = pool_size
    if embeddings is not None:
        width = max(embeddings.image.shape[1], embeddings.text.shape[1])
        elements = max(elements, history_length * width)
    return min(query_chunk_size, max(1, pair_chunk_size // elements))
