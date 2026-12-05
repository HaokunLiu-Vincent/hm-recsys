"""The RRF Recall@300 and the overlap of a union on one week (v2-s2-m3; torch on the CPU).

docs/proposal.md §5.6. The RRF order is v2-s1-m1's (hmrec.recall_diagnosis.measure.
rrf_top_pairs): rrf = sum over the channels within their quota, in the order of the channels,
of 1 / (k + rank), in float64 and stored as float32; per query rrf DESC, best rank ASC,
article_idx ASC. It needs the exact ranks, so it is measured on the week's pairs
(hmrec.union_search.pairs) for every union that is reported, after the allocation.

How it stays cheap: one int64 key orders the pairs of a query exactly as that sort,

    key = bits(rrf as float32) << 28 | (2047 - best rank) << 17 | (131071 - article_idx)

(a positive float32's bits order as its value, 31 bits; best rank <= 2047 and article_idx < 2**17,
checked), so the first `top` pairs of a query are those whose key is at least the query's
top-th largest key, found by torch.topk on the CPU over a [queries, pairs] block of a chunk.

Torch side; no lightgbm.
"""

from dataclasses import dataclass

import numpy as np
import torch

from hmrec.union_search.pairs import ARTICLE_BITS, ARTICLE_MASK, WeekPairs
from hmrec.union_search.settings import Quotas
from hmrec.union_search.tables import WeekOverlap

# The best rank fits 11 bits: every quota is at most 2,047 (the second run of part A reads up to
# 1,500; the first run's quotas were at most 1,000, and 10 bits gave it the same order).
RANK_BITS = 11
MAX_RANK = (1 << RANK_BITS) - 1
SCORE_SHIFT = RANK_BITS + ARTICLE_BITS


def quota_vector(channels: tuple[str, ...], quotas: Quotas) -> np.ndarray:
    """int64 [C]: each column's quota, 0 for a channel the union does not hold.

    Raises:
        ValueError: If a quota names an unknown channel or is above 2,047.
    """
    unknown = set(quotas) - set(channels)
    if unknown or any(quota > MAX_RANK for quota in quotas.values()):
        raise ValueError(f"quotas {quotas} name unknown channels or exceed {MAX_RANK}")
    return np.array([quotas.get(channel, 0) for channel in channels], dtype=np.int64)


@dataclass(frozen=True)
class ChunkTensors:
    """The pairs of a chunk of queries as tensors, prepared once for every union.

    Attributes:
        ranks: int16 [n, C]: the rank, ABSENT (32767) where the channel has none, so that
            `rank <= quota` alone tells whether a pair is within a quota.
        terms: per channel, float64 [n]: 1 / (k + rank), 0 where the channel has none.
        articles: int64 [n].
        query_rows: int64 [n]: the row of the pair's query within the chunk.
        positions: int64 [n]: the pair's position within its query.
        is_label: bool [n].
        n_queries: Queries in the chunk.
        width: The most pairs of a query in the chunk.
    """

    ranks: torch.Tensor
    terms: tuple[torch.Tensor, ...]
    articles: torch.Tensor
    query_rows: torch.Tensor
    positions: torch.Tensor
    is_label: torch.Tensor
    n_queries: int
    width: int


ABSENT = 32767


def chunk_tensors(pairs: WeekPairs, first: int, last: int, k: int) -> ChunkTensors:
    """The pairs of query rows first..last-1, with the RRF terms of every channel (k: RRF k)."""
    start, stop = int(pairs.offsets[first]), int(pairs.offsets[last])
    lengths = np.diff(pairs.offsets[first : last + 1])
    query_rows = np.repeat(np.arange(last - first, dtype=np.int64), lengths)
    positions = (
        np.arange(stop - start, dtype=np.int64) - (pairs.offsets[first:last] - start)[query_rows]
    )
    raw = torch.from_numpy(pairs.ranks[start:stop])
    ranks = torch.where(raw > 0, raw, torch.full_like(raw, ABSENT))
    terms = tuple(
        torch.where(raw[:, c] > 0, 1.0 / (k + raw[:, c].to(torch.float64)), 0.0).contiguous()
        for c in range(raw.shape[1])
    )
    return ChunkTensors(
        ranks=ranks,
        terms=terms,
        articles=torch.from_numpy(pairs.articles[start:stop].astype(np.int64)),
        query_rows=torch.from_numpy(query_rows),
        positions=torch.from_numpy(positions),
        is_label=torch.from_numpy(pairs.is_label[start:stop]),
        n_queries=last - first,
        width=int(lengths.max(initial=0)),
    )


def rrf_keys(chunk: ChunkTensors, quotas: np.ndarray) -> torch.Tensor:
    """int64 [n]: the order key of every pair within the quotas, -1 for the others."""
    n_pairs = chunk.articles.shape[0]
    limits = torch.from_numpy(quotas.astype(np.int16))
    within = chunk.ranks <= limits[None, :]
    scores = torch.zeros(n_pairs, dtype=torch.float64)
    zero = torch.zeros((), dtype=torch.float64)
    for column, quota in enumerate(quotas.tolist()):
        if quota > 0:
            # One channel at a time, in the channels' order: the summation order of v2-s1-m1.
            scores.add_(torch.where(within[:, column], chunk.terms[column], zero))
    best = torch.where(within, chunk.ranks, torch.full_like(chunk.ranks, MAX_RANK))
    best = best.min(dim=1).values.to(torch.int64)
    kept = within.any(dim=1)
    bits = scores.to(torch.float32).view(torch.int32).to(torch.int64)
    keys = (
        (bits << SCORE_SHIFT)
        | ((MAX_RANK - best) << ARTICLE_BITS)
        | (ARTICLE_MASK - chunk.articles)
    )
    return torch.where(kept, keys, torch.full_like(keys, -1))


def top_mask(chunk: ChunkTensors, keys: torch.Tensor, top: int) -> torch.Tensor:
    """Bool [n]: the pair is within the quotas and among the first `top` of its query."""
    if chunk.width == 0:
        return torch.zeros_like(keys, dtype=torch.bool)
    dense = torch.full((chunk.n_queries, chunk.width), -1, dtype=torch.int64)
    dense[chunk.query_rows, chunk.positions] = keys
    depth = min(top, chunk.width)
    threshold = torch.topk(dense, depth, dim=1).values[:, -1]
    return (keys >= 0) & (keys >= threshold[chunk.query_rows])


def week_rrf_hits(
    pairs: WeekPairs, quota_sets: list[np.ndarray], rrf: tuple[int, int], chunk_size: int
) -> np.ndarray:
    """For each union: the sum over the week's queries of (labels in its RRF top) / |L(q)|.

    Args:
        pairs: The week's pairs.
        quota_sets: One quota vector (quota_vector) per union.
        rrf: (k, top).
        chunk_size: Queries per chunk (memory only).

    Returns:
        float64 [n_unions]. RRF Recall@top of the week is this / the week's queries.
    """
    k, top = rrf
    totals = np.zeros(len(quota_sets), dtype=np.float64)
    weights = 1.0 / pairs.n_labels.astype(np.float64)
    for first in range(0, pairs.query_ids.size, chunk_size):
        last = min(first + chunk_size, pairs.query_ids.size)
        chunk = chunk_tensors(pairs, first, last, k)
        for position, quotas in enumerate(quota_sets):
            in_top = top_mask(chunk, rrf_keys(chunk, quotas), top)
            hit_rows = chunk.query_rows[in_top & chunk.is_label].numpy()
            hits = np.bincount(hit_rows, minlength=chunk.n_queries)
            totals[position] += float(np.dot(hits, weights[first:last]))
    return totals


def week_overlap(pairs: WeekPairs, quotas: np.ndarray, chunk_size: int) -> WeekOverlap:
    """The overlap of the channels at the quotas, over the week's pairs."""
    n_channels = quotas.size
    rows = np.zeros(n_channels, dtype=np.int64)
    unique_rows = np.zeros(n_channels, dtype=np.int64)
    hits = np.zeros(n_channels, dtype=np.float64)
    unique_hits = np.zeros(n_channels, dtype=np.float64)
    shared = np.zeros((n_channels, n_channels), dtype=np.float64)
    union_pairs = channel_sum = 0
    weights = 1.0 / pairs.n_labels.astype(np.float64)
    for first in range(0, pairs.query_ids.size, chunk_size):
        last = min(first + chunk_size, pairs.query_ids.size)
        chunk = chunk_tensors(pairs, first, last, 1)
        inside = chunk.ranks <= torch.from_numpy(quotas.astype(np.int16))[None, :]
        count = inside.sum(dim=1)
        alone = inside & (count == 1)[:, None]
        label = chunk.is_label[:, None]
        pair_weight = torch.from_numpy(weights[first:last])[chunk.query_rows]
        rows += inside.sum(dim=0).numpy()
        unique_rows += alone.sum(dim=0).numpy()
        hits += ((inside & label).to(torch.float64) * pair_weight[:, None]).sum(dim=0).numpy()
        unique_hits += ((alone & label).to(torch.float64) * pair_weight[:, None]).sum(dim=0).numpy()
        member = inside.to(torch.float64)
        shared += (member.T @ member).numpy()
        union_pairs += int((count > 0).sum())
        channel_sum += int(count.sum())
    return WeekOverlap(
        rows,
        unique_rows,
        hits,
        unique_hits,
        shared.round().astype(np.int64),
        union_pairs,
        channel_sum,
    )
