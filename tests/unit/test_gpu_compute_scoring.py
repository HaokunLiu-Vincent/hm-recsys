"""Torch scoring against the numpy path (hmrec.gpu_compute.scoring; v2-s1-m2).

On the CPU, ci runs the torch path the GPU job runs on CUDA: same selection rule
(every item >= the quota-th best score of its row, ties kept), the stored score from
dot_pairs and the order from rank_candidates.
"""

import numpy as np
import polars as pl
import torch

from hmrec.gpu_compute.scoring import candidates_from_vectors_torch, select_top_items_torch
from hmrec.recall.r5_wals import WALS_SPEC
from hmrec.recall.vector_scoring import candidates_from_vectors, select_top_items
from hmrec.vectors import UserItemVectors

CPU = torch.device("cpu")


def random_vectors(seed: int) -> UserItemVectors:
    """40 users (customers 100..139) and 300 items (articles 0..299), 16 dimensions."""
    generator = np.random.default_rng(seed)
    return UserItemVectors(
        user_customer_idx=np.arange(100, 140, dtype=np.int32),
        user_vectors=generator.normal(size=(40, 16)).astype(np.float32),
        item_article_idx=np.arange(300, dtype=np.int32),
        item_vectors=generator.normal(size=(300, 16)).astype(np.float32),
    )


def test_the_torch_path_on_the_cpu_returns_the_numpy_paths_candidates() -> None:
    vectors = random_vectors(7)
    # 45 queries: customers 95..139, so the first five have no vector and get no rows.
    queries = pl.DataFrame(
        {
            "query_id": np.arange(45, dtype=np.int32),
            "customer_idx": np.arange(95, 140, dtype=np.int32),
        }
    )
    pool = pl.DataFrame({"article_idx": np.arange(0, 300, 2, dtype=np.int32)})  # 150 active
    for quota in (1, 10, 150, 200):
        numpy_lists = candidates_from_vectors(queries, vectors, pool, quota, 16, 1000, WALS_SPEC)
        torch_lists = candidates_from_vectors_torch(
            queries, vectors, pool, quota, 16, 1000, WALS_SPEC, CPU
        )
        assert torch_lists.equals(numpy_lists), quota
        assert torch_lists["query_id"].min() == 5  # queries 0-4 have no vector
        assert set(torch_lists["article_idx"].to_list()) <= set(range(0, 300, 2))


def test_the_selection_keeps_every_tie_at_the_quota_like_numpy() -> None:
    # User 0 scores items 0 and 1 the same (1.0) and item 2 lower: quota 1 keeps both ties.
    users = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    items = np.array([[1.0, 0.0], [1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    rows, positions = select_top_items_torch(torch.from_numpy(users), torch.from_numpy(items), 1)
    numpy_rows, numpy_positions = select_top_items(users, items, 1)
    assert list(zip(rows.tolist(), positions.tolist(), strict=True)) == [(0, 0), (0, 1), (1, 2)]
    assert rows.tolist() == numpy_rows.tolist() and positions.tolist() == numpy_positions.tolist()
    # Fewer items than the quota: every pair.
    rows, positions = select_top_items_torch(torch.from_numpy(users), torch.from_numpy(items), 5)
    assert rows.tolist() == [0, 0, 0, 1, 1, 1] and positions.tolist() == [0, 1, 2, 0, 1, 2]
