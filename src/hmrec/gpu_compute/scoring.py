"""Top-k scoring of user and item vectors with torch, on the CPU or on CUDA (v2-s1-m2).

The same contract as hmrec.recall.vector_scoring, which stays the numpy path of v1
and of the weekly pipeline. Only the SELECTION is done with torch:

    scores  = U @ I.T                         float32 [chunk users, active items]
    keep    = scores >= the quota-th best score of the row (ties all kept)

as select_top_items does with numpy. Everything after it is the numpy path's own
code: the stored score comes from hmrec.vectors.dot_pairs and the order and the cut
from hmrec.recall.base.rank_candidates (score DESC, article_idx ASC). So the two paths
can differ only where the float32 products of numpy's BLAS and torch's kernels differ
at the cutoff: a near-tie at place k can keep another last article. How often lists
differ is measured, not assumed (hmrec.gpu_compute.equivalence).

The item vectors of A(a) are moved to the device once; each chunk of queries moves
its user vectors and brings back the selected (row, item) positions only.
"""

import numpy as np
import polars as pl
import torch

from hmrec.recall.base import (
    ARTICLE_IDX,
    CUSTOMER_IDX,
    QUERY_ID,
    SCORE,
    OutputSpec,
    rank_candidates,
)
from hmrec.vectors import UserItemVectors, dot_pairs, lookup_rows


def select_top_items_torch(
    user_vectors: torch.Tensor, item_vectors: torch.Tensor, quota: int
) -> tuple[np.ndarray, np.ndarray]:
    """For each user row, every item whose score is >= that user's quota-th best score.

    The contract of hmrec.recall.vector_scoring.select_top_items, with torch.

    Args:
        user_vectors: float32 [n_users_chunk, dim], on the device.
        item_vectors: float32 [n_items, dim], on the same device.
        quota: Number of items wanted per user.

    Returns:
        (user_rows, item_rows): int64 numpy arrays of the same length, positions
        into the two inputs, ordered by user row then item.
    """
    n_users, n_items = user_vectors.shape[0], item_vectors.shape[0]
    if n_items <= quota:
        users = np.repeat(np.arange(n_users, dtype=np.int64), n_items)
        items = np.tile(np.arange(n_items, dtype=np.int64), n_users)
        return users, items
    scores = user_vectors @ item_vectors.T  # float32 [n_users_chunk, n_items]
    # The quota-th largest value of each row; ties at it are kept by the >= below.
    threshold = torch.topk(scores, quota, dim=1, largest=True, sorted=True).values[:, -1]
    user_rows, item_rows = torch.nonzero(scores >= threshold[:, None], as_tuple=True)
    return user_rows.cpu().numpy().astype(np.int64), item_rows.cpu().numpy().astype(np.int64)


def score_query_chunk_torch(
    queries: pl.DataFrame,
    vectors: UserItemVectors,
    active_item_rows: np.ndarray,
    active_items: torch.Tensor,
    quota: int,
    pair_chunk_size: int,
    spec: OutputSpec,
) -> pl.DataFrame:
    """Top-quota active articles for a chunk of queries whose customers have a vector.

    Args:
        queries: One row per query; columns query_id, customer_idx (all with a vector).
        vectors: The channel's vectors (numpy, on the CPU).
        active_item_rows: Rows of vectors.item_vectors in A(a), int64 [n_active].
        active_items: The same rows as a float32 tensor on the device [n_active, dim].
        quota: Candidates per query.
        pair_chunk_size: Passed to dot_pairs.
        spec: The channel's output declaration.

    Returns:
        Candidates valid for `spec`.
    """
    user_rows = lookup_rows(vectors.user_customer_idx, queries[CUSTOMER_IDX].to_numpy())
    users = torch.from_numpy(np.ascontiguousarray(vectors.user_vectors[user_rows])).to(
        active_items.device
    )
    chunk_rows, item_positions = select_top_items_torch(users, active_items, quota)
    customers = queries[CUSTOMER_IDX].to_numpy()[chunk_rows]
    articles = vectors.item_article_idx[active_item_rows[item_positions]]
    # The stored score is dot_pairs, as in the numpy path (the *_dot feature's function).
    scores = dot_pairs(vectors, customers, articles, pair_chunk_size)
    scored = pl.DataFrame(
        {
            QUERY_ID: queries[QUERY_ID].to_numpy()[chunk_rows],
            ARTICLE_IDX: articles,
            SCORE: scores,
        },
        schema={QUERY_ID: pl.Int32, ARTICLE_IDX: pl.Int32, SCORE: pl.Float32},
    )
    return rank_candidates(scored, spec, quota)


def candidates_from_vectors_torch(
    queries: pl.DataFrame,
    vectors: UserItemVectors,
    active_pool: pl.DataFrame,
    quota: int,
    query_chunk_size: int,
    pair_chunk_size: int,
    spec: OutputSpec,
    device: torch.device,
) -> pl.DataFrame:
    """Candidates for all queries, in chunks of queries; the numpy path's contract.

    Queries whose customer has no vector get no rows, as in candidates_from_vectors.

    Args:
        queries: One row per query; columns query_id, customer_idx.
        vectors: The channel's vectors.
        active_pool: A(a); column article_idx.
        quota: Candidates per query.
        query_chunk_size: Queries scored together (configs/base.yaml).
        pair_chunk_size: Pairs per dot_pairs call (configs/base.yaml).
        spec: The channel's output declaration.
        device: Where the products and the selection run.

    Returns:
        Candidates valid for `spec`, sorted by (query_id, rank).
    """
    if query_chunk_size <= 0:
        raise ValueError(f"query_chunk_size must be > 0, got {query_chunk_size}")
    active_rows = lookup_rows(vectors.item_article_idx, active_pool[ARTICLE_IDX].to_numpy())
    active_rows = np.sort(active_rows[active_rows >= 0])
    has_vector = lookup_rows(vectors.user_customer_idx, queries[CUSTOMER_IDX].to_numpy()) >= 0
    scorable = queries.select(QUERY_ID, CUSTOMER_IDX).filter(pl.Series(has_vector)).sort(QUERY_ID)
    if scorable.height == 0 or active_rows.size == 0:
        return spec.schema.to_frame()
    active_items = torch.from_numpy(
        np.ascontiguousarray(vectors.item_vectors[active_rows], dtype=np.float32)
    ).to(device)
    chunks: list[pl.DataFrame] = []
    for start in range(0, scorable.height, query_chunk_size):
        chunk = scorable.slice(start, query_chunk_size)
        chunks.append(
            score_query_chunk_torch(
                chunk, vectors, active_rows, active_items, quota, pair_chunk_size, spec
            )
        )
    return pl.concat(chunks)
