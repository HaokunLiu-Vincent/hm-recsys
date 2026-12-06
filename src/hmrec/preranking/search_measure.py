"""The measure of a scored part of a week's table (v2-s3-m1; docs/proposal.md §5.8).

A model's order of a query's candidates: score DESC, article_idx ASC (a NaN score last). The
sums are m0's (hmrec.preranking.measure: recall_sum, new_hits, nohist_recall_sum at each depth
and K, and the union's at each depth), so a learned arm and m0's untrained baselines are
measured alike. Only the rows of a query with depth <= d take part at the depth d.

The top K of every query at once, without sorting the rows: each row gets one integer key,

    key = (descending_bits(score) << 32) | article_idx      (uint64; smaller = earlier)

where descending_bits orders the float32 scores from the highest to the lowest (-0.0 is taken
as 0.0, a NaN is the lowest). Keys are unique within a query, so the K-th smallest key of a
query is its threshold and a row is in the top K iff its key <= the threshold: one
numpy.partition per part over a [queries, longest query] matrix (unused cells hold the largest
key). tests/unit/test_preranking_search_measure.py checks it against m0's sort.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hmrec.preranking.measure import WeekSums
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.pairs import LABEL_KEY_BITS

LOWEST = np.uint64(np.iinfo(np.uint64).max)
SIGN_BIT = np.uint32(0x80000000)
ALL_BITS = np.uint32(0xFFFFFFFF)


@dataclass(frozen=True)
class PartRows:
    """The rows of one part of a week's table, grouped by query (contiguous).

    Attributes:
        articles: int64 [N].
        depth: int16 [N]: the shallowest of the lock's depths that holds the pair.
        query_row: int64 [N]: the row's query, 0..Q-1, in the order of the part.
        position: int64 [N]: the row's position within its query's rows.
        longest: The most rows of a query of the part.
        label: bool [N]: the pair is a label of the week.
        new: bool [N]: the pair is a label of a new article.
        weight: float64 [N]: 1 / |L(q)| of the row's query.
        no_history: bool [N]: the row's customer bought nothing before the anchor.
    """

    articles: np.ndarray
    depth: np.ndarray
    query_row: np.ndarray
    position: np.ndarray
    longest: int
    label: np.ndarray
    new: np.ndarray
    weight: np.ndarray
    no_history: np.ndarray


def part_rows(
    query_ids: np.ndarray, articles: np.ndarray, depth: np.ndarray, labels: WeekLabels
) -> PartRows:
    """The part's rows with their query layout and their label flags.

    Raises:
        ValueError: If a query's rows are not contiguous or a query is not one of the week's.
    """
    query_row, position, longest = query_layout(query_ids)
    keys = (query_ids.astype(np.int64) << LABEL_KEY_BITS) | articles.astype(np.int64)
    found = np.searchsorted(labels.label_keys, keys)
    inside = found < labels.label_keys.size
    label = np.zeros(keys.size, dtype=bool)
    label[inside] = labels.label_keys[found[inside]] == keys[inside]
    new = np.zeros(keys.size, dtype=bool)
    new[label] = labels.new_article[found[label]]
    rows = np.searchsorted(labels.query_ids, query_ids)
    if (rows >= labels.query_ids.size).any() or (labels.query_ids[rows] != query_ids).any():
        raise ValueError("a query of the part is not one of the week's queries")
    weight = 1.0 / labels.labels_per_query.astype(np.float64)[rows]
    return PartRows(articles.astype(np.int64), depth, query_row, position, longest, label, new,
                    weight, labels.no_history[rows])  # fmt: skip


def query_layout(query_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(query_row int64 [N], position int64 [N], the longest query) of rows grouped by query.

    Raises:
        ValueError: If a query's rows are not contiguous.
    """
    starts = np.flatnonzero(np.r_[True, query_ids[1:] != query_ids[:-1]])
    if np.unique(query_ids[starts]).size != starts.size:
        raise ValueError("the rows of a query are not contiguous in the part")
    lengths = np.diff(np.r_[starts, query_ids.size])
    query_row = np.repeat(np.arange(starts.size), lengths)
    position = np.arange(query_ids.size) - np.repeat(starts, lengths)
    return query_row, position, int(lengths.max())


def order_keys(scores: np.ndarray, articles: np.ndarray) -> np.ndarray:
    """uint64 [N]: the keys of the order score DESC, article_idx ASC (see the module docstring).

    Args:
        scores: float32 [N].
        articles: int64 [N] (below 2**32).
    """
    values = scores.astype(np.float32) + np.float32(0.0)  # -0.0 + 0.0 = 0.0
    bits = values.view(np.uint32)
    negative = (bits & SIGN_BIT) != 0
    ascending = np.where(negative, ~bits, bits | SIGN_BIT)
    descending = ALL_BITS - ascending
    descending[np.isnan(values)] = ALL_BITS
    return (descending.astype(np.uint64) << np.uint64(32)) | articles.astype(np.uint64)


def top_masks(
    rows: PartRows, keys: np.ndarray, included: np.ndarray, ks: Sequence[int]
) -> dict[int, np.ndarray]:
    """K -> bool [N]: the included row is among the first K included rows of its query."""
    return top_masks_of((rows.query_row, rows.position, rows.longest), keys, included, ks)


def top_masks_of(
    layout: tuple[np.ndarray, np.ndarray, int],
    keys: np.ndarray,
    included: np.ndarray,
    ks: Sequence[int],
) -> dict[int, np.ndarray]:
    """top_masks from the query layout (query_row, position, longest; query_layout)."""
    query_row, position, longest = layout
    queries = int(query_row[-1]) + 1 if query_row.size else 0
    matrix = np.full((queries, longest), LOWEST, dtype=np.uint64)
    matrix[query_row, position] = np.where(included, keys, LOWEST)
    kth = sorted({min(k, longest) - 1 for k in ks})
    ordered = np.partition(matrix, kth, axis=1)
    masks = {}
    for k in ks:
        threshold = ordered[:, min(k, longest) - 1]
        masks[k] = included & (keys <= threshold[query_row])
    return masks


def masked_sums(rows: PartRows, mask: np.ndarray) -> np.ndarray:
    """[sum of the weights of the label rows, new-article labels, the same over no-history]."""
    hits = mask & rows.label
    return np.array([
        float(rows.weight[hits].sum()), float(np.count_nonzero(hits & rows.new)),
        float(rows.weight[hits & rows.no_history].sum()),
    ])  # fmt: skip


def add_union(sums: WeekSums, rows: PartRows, depths: Sequence[int]) -> None:
    """Add the part's union sums (every row of the depth) at each depth."""
    for depth in depths:
        sums.add_union(depth, masked_sums(rows, rows.depth <= depth))


def add_scored(
    sums: WeekSums,
    rows: PartRows,
    scored: tuple[str, np.ndarray],
    cuts: tuple[Sequence[int], Sequence[int]],
) -> None:
    """Add a scored part to the sums at each depth and K, under the key (point, depth, K).

    Args:
        sums: The week's sums (WeekSums.top keyed by (point, depth, K)).
        rows: The part's rows.
        scored: (the point's name, float32 [N] scores).
        cuts: (the depths, the Ks).
    """
    point, scores = scored
    keys = order_keys(scores, rows.articles)
    depths, ks = cuts
    for depth in depths:
        masks = top_masks(rows, keys, rows.depth <= depth, ks)
        for k, mask in masks.items():
            sums.add_top((point, depth, k), masked_sums(rows, mask))
