"""The V path: a week's pre-ranking table at the locked depth and its samples (v2-s4-m0).

docs/proposal.md §5.10, items 2 and 3. For each chunk of queries, stage 3's code
(hmrec.preranking.pairs, through hmrec.preranking.week.chunk_pairs) gives every pair of the
locked union at 1,500 with each channel's rank and score, the depth, n_channels, best_rank and
rrf_score over the six channels at 1,500, exactly as for an F week. Then:

    table    the pairs with depth <= the locked depth, with every other column added by stage
             3's table_rows. No column of the table depends on the other rows of its query,
             so keeping rows first gives the F weeks' values (the check of F4 shows it).
    samples  the lock's sampling (configs/v2/prerank.lock.yaml): stage 3's draw
             (hmrec.preranking.samples.sample_rows, seed 42, 160 negatives per positive in
             drawn order) on EVERY pair at 1,500, as for a D week; then the positives and the
             first 40 x P negatives (P = the query's positives at 1,500; nested_mask), and of
             those only the rows with depth <= the locked depth, each with every column of the
             table. These are exactly the rows the lock's training reads from stage 3's samples
             of an F week (hmrec.preranking.search_inputs.row_filter).

This module imports neither torch nor lightgbm; the labels are passed in.
"""

from collections.abc import Callable

import numpy as np
import polars as pl

from hmrec.preranking.columns import ARTICLE_IDX, DEPTH, DRAW, LABEL, POSITIVES, QUERY_ID
from hmrec.preranking.samples import nested_mask, sample_rows

KEYS = [QUERY_ID, ARTICLE_IDX]


def kept_pairs(pairs: pl.DataFrame, depth: int) -> pl.DataFrame:
    """The pairs with depth <= `depth` (the locked depth), in their order."""
    return pairs.filter(pl.col(DEPTH) <= depth)


def table_part(
    pairs: pl.DataFrame, depth: int, rows_of: Callable[[pl.DataFrame], pl.DataFrame]
) -> pl.DataFrame:
    """One part of the table at the locked depth.

    Args:
        pairs: Every pair of the chunk at 1,500 with the base columns of stage 3's pairs
            (sorted by query_id, article_idx).
        depth: The locked depth.
        rows_of: Stage 3's table_rows with the week's sources (adds every other column).
    """
    return rows_of(kept_pairs(pairs, depth))


def sample_part(
    pairs: pl.DataFrame,
    is_label: np.ndarray,
    table: pl.DataFrame,
    sampling: tuple[int, int, int, int],
) -> pl.DataFrame:
    """One part of the samples by the lock's sampling (see the module docstring).

    Args:
        pairs: Every pair of the chunk at 1,500 (sorted by query_id, article_idx), with depth.
        is_label: bool [P], aligned with `pairs`.
        table: The chunk's table part at the locked depth (table_part).
        sampling: (seed, negatives drawn per positive, negatives kept per positive, depth).

    Returns:
        The kept rows in drawn order: every column of `table`, then label, draw and
        query_positives.

    Raises:
        ValueError: If a kept row is not in the table part.
    """
    seed, drawn_count, kept_count, depth = sampling
    drawn = sample_rows(pairs.select(*KEYS, DEPTH), is_label, seed, drawn_count)
    kept = drawn.filter(nested_mask(kept_count) & (pl.col(DEPTH) <= depth))
    sample = kept.select(*KEYS, LABEL, DRAW, POSITIVES).join(
        table, on=KEYS, how="left", maintain_order="left"
    )
    if sample[DEPTH].null_count() > 0:
        raise ValueError("a sampled row at the locked depth is not in the table part")
    return sample.select(*table.columns, LABEL, DRAW, POSITIVES)
