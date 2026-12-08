"""The data order of a DCNv2 training: whole queries, shuffled every epoch (v2-s4-m2).

docs/proposal.md §5.12. Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/neural_ranker/data_order.py: QueryPool.batches, the order `shuffled`): each epoch draws
ONE permutation of all queries of the four training weeks from the seed's NumPy generator, and
packs consecutive queries of that permutation whole into batches of at most batch_rows rows (a
longer query is a batch of its own). Every row is in exactly one batch of an epoch, next to the
other rows of its query. The order is not searched (docs/proposal.md §8).

A batch also carries the padded gather indices of the loss (stage 3's cold_mlp.bucket_gathers),
made from its query sizes.

Torch side (the gathers' module loads torch); no lightgbm.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from hmrec.preranking.cold_mlp import bucket_gathers


@dataclass(frozen=True)
class Queries:
    """The training rows' queries: each one's first row and its number of rows (int64 [Q])."""

    starts: np.ndarray
    sizes: np.ndarray

    @property
    def count(self) -> int:
        """The number of queries."""
        return int(self.starts.size)


@dataclass(frozen=True)
class ShuffledBatch:
    """One batch: its rows (int64 [n], query by query), its query sizes and the loss's gathers."""

    rows: np.ndarray
    sizes: np.ndarray
    gathers: tuple[np.ndarray, ...]


def queries_of(query_ids: np.ndarray) -> Queries:
    """The queries of rows whose queries are consecutive.

    Raises:
        ValueError: If there is no row, or a query's rows are not consecutive.
    """
    if query_ids.size == 0:
        raise ValueError("no training row")
    starts = np.flatnonzero(np.r_[True, query_ids[1:] != query_ids[:-1]]).astype(np.int64)
    if np.unique(query_ids[starts]).size != starts.size:
        raise ValueError("a query's training rows are not consecutive")
    sizes = np.diff(np.r_[starts, query_ids.size]).astype(np.int64)
    return Queries(starts, sizes)


def epoch_batches(
    queries: Queries, generator: np.random.Generator, batch_rows: int
) -> Iterator[ShuffledBatch]:
    """One epoch: one permutation of the queries, packed whole into batches.

    Draws exactly one permutation from the generator per call.

    Raises:
        ValueError: If batch_rows is not positive.
    """
    if batch_rows <= 0:
        raise ValueError("batch_rows must be positive")
    order = generator.permutation(queries.count)
    lengths = queries.sizes[order]
    ends = np.cumsum(lengths)
    position, consumed = 0, 0
    while position < order.size:
        # The reference's packing: every query whose end stays within batch_rows of the rows
        # already consumed; at least one query.
        stop = max(position + 1, int(np.searchsorted(ends, consumed + batch_rows, "right")))
        chosen = order[position:stop]
        sizes = lengths[position:stop]
        before = np.cumsum(sizes) - sizes
        rows = np.repeat(queries.starts[chosen] - before, sizes) + np.arange(int(sizes.sum()))
        gathers = tuple(gather.astype(np.int64) for gather in bucket_gathers(sizes))
        yield ShuffledBatch(rows, sizes, gathers)
        consumed = int(ends[stop - 1])
        position = stop
