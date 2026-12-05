"""R4 as a feature source: what scores any (customer, article) pair of a week (v2-s3-m0).

docs/proposal.md §5.7, G3. R4 is not a candidate source (the lock lists it outside the union);
it only scores the pairs that are already candidates. With the locked R4 configuration
(v1's lock, its sha256 checked: alpha, the fit and seed windows, the neighbours per seed):

    S(u, j) = sum over the distinct seeds i of u of q_ui * s(i -> j)
              (docs/v1/proposal.md §5 R4; hmrec.recall.r4_itemcf.score_query_chunk)

where s(i -> j) is kept only for the Top-K_n active neighbours j of each seed (R4's own
neighbour table). What is needed to score any pair is therefore the week's two tables:

    seeds       one row per (query_id, seed article): seed_weight (q_ui)
    neighbours  one row per (seed, kept neighbour): similarity (s(i -> j))

built once per week from the history before the anchor by R4's own code
(ItemCFChannel.build_neighbors) and written to prerank/{week}/r4_source/. A pair gets
icf_pair_score = S(u, j) if S(u, j) > 0, NaN otherwise (no seed, or no seed keeps j). For the
pairs R4 itself returns, this is R4's score.

This module imports neither torch nor lightgbm, and reads no label.
"""

import numpy as np
import polars as pl
from scipy import sparse

from hmrec.recall.base import ARTICLE_IDX, QUERY_ID, SCORE, RecallInputs
from hmrec.recall.r4_itemcf import (
    NEIGHBOR_IDX,
    SEED_IDX,
    SEED_WEIGHT,
    SIMILARITY,
    ItemCFChannel,
    score_query_chunk,
    similarity_matrix,
)

R4 = "r4_itemcf"
SEEDS_FILE, NEIGHBORS_FILE = "seeds.parquet", "neighbors.parquet"
ICF_PAIR_SCORE = "icf_pair_score"


def r4_tables(
    channel: ItemCFChannel, queries: pl.DataFrame, inputs: RecallInputs
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """The week's seeds and kept neighbours with the channel's alpha, and the catalog size.

    Args:
        channel: R4 with the locked configuration.
        queries: The week's queries; query_id, customer_idx.
        inputs: The week's inputs (the history before the anchor, the active pool).

    Returns:
        (seeds: query_id, article_idx, seed_weight; neighbours: seed_idx, neighbor_idx,
        similarity; n_articles).
    """
    alpha = channel.config.alpha
    neighbors = channel.build_neighbors(queries, inputs, [alpha])
    seeds = neighbors.query_seeds.select(QUERY_ID, ARTICLE_IDX, SEED_WEIGHT)
    table = neighbors.tables[alpha].select(SEED_IDX, NEIGHBOR_IDX, SIMILARITY)
    return seeds, table, neighbors.n_articles


def week_similarity(neighbors: pl.DataFrame, n_articles: int) -> sparse.csr_array:
    """The kept s(i -> j) of the week as a sparse matrix [n_articles, n_articles] (once a week)."""
    return similarity_matrix(neighbors, n_articles)


def pair_scores(
    pairs: pl.DataFrame, seeds: pl.DataFrame, similarity: sparse.csr_array, n_articles: int
) -> np.ndarray:
    """icf_pair_score of every pair, float32 [P], in the pairs' order (NaN: no score).

    Args:
        pairs: One row per (query_id, article_idx) of a chunk of queries.
        seeds: The week's seeds (r4_tables), any superset of the chunk's queries.
        similarity: The week's kept neighbours as a matrix (week_similarity).
        n_articles: The catalog size.
    """
    wanted = pairs.select(QUERY_ID).unique()
    chunk_seeds = seeds.join(wanted, on=QUERY_ID, how="semi").sort(QUERY_ID, ARTICLE_IDX)
    if chunk_seeds.height == 0:
        return np.full(pairs.height, np.nan, dtype=np.float32)
    scores = score_query_chunk(chunk_seeds, similarity, n_articles)
    # S is summed in float64 by the sparse product and stored as float32, as R4's own scores.
    scored = pairs.select(QUERY_ID, ARTICLE_IDX).join(
        scores, on=[QUERY_ID, ARTICLE_IDX], how="left", maintain_order="left"
    )
    return scored[SCORE].cast(pl.Float32).fill_null(np.nan).to_numpy()
