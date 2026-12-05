"""The pairs of a chunk of queries from the lock's frozen candidates (v2-s3-m0).

docs/proposal.md §5.7. Part c of every channel's folder of a week (states/s2m3-candidates,
search/{week}/{channel}/part-c.parquet, checked by its record once per week) holds the rows of
the same queries, so the pairs of chunk c are the union of the six parts, one row per
(query_id, article_idx), with each channel's rank and score (NaN where it did not return the
pair). The frozen files hold each channel at its locked quota (the lock's deepest depth), so
these are exactly the lock's union at 1,500 (tested on a hand example).

The base columns computed from the ranks (docs/proposal.md §5.7; v1's definitions,
configs/features.yaml):

    depth        the shallowest depth of the lock whose quotas hold the pair: some channel
                 returns it at a rank <= its quota at that depth (the depths are nested)
    n_channels   the channels that return the pair
    best_rank    the smallest rank over the channels
    rrf_score    sum over the channels that return the pair of 1 / (k + rank), k = 60, summed
                 in float64 in the lock's channel order and stored as float32

This module imports neither torch nor lightgbm, and reads no label.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from hmrec.frozen_candidates.lock import LockDepth
from hmrec.preranking.columns import ARTICLE_IDX, DEPTH, QUERY_ID
from hmrec.recall.base import RANK, SCORE

# The channel -> the prefix of its rank and score columns (v1's prefixes where v1 has them).
PREFIXES: dict[str, str] = {
    "r1_popularity": "pop", "r2_repurchase": "rep", "r3_sibling": "sib", "r5_wals": "wals",
    "r6_twotower": "tt", "r7_coldstart": "r7",
}  # fmt: skip
N_CHANNELS, BEST_RANK, RRF_SCORE = "n_channels", "best_rank", "rrf_score"


def rank_column(channel: str) -> str:
    """The rank column of a channel, e.g. "tt_rank"."""
    return f"{PREFIXES[channel]}_rank"


def score_column(channel: str) -> str:
    """The score column of a channel, e.g. "tt_score"."""
    return f"{PREFIXES[channel]}_score"


def channel_rows(part: Path, channel: str) -> pl.DataFrame:
    """One channel's part: query_id, article_idx and its rank and score as float32."""
    return pl.read_parquet(part, columns=[QUERY_ID, ARTICLE_IDX, RANK, SCORE]).select(
        pl.col(QUERY_ID).cast(pl.Int32),
        pl.col(ARTICLE_IDX).cast(pl.Int32),
        pl.col(RANK).cast(pl.Float32).alias(rank_column(channel)),
        pl.col(SCORE).cast(pl.Float32).alias(score_column(channel)),
    )


def union_rows(parts: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    """The union of the channels' rows: one row per pair, each channel's two columns.

    Args:
        parts: Channel -> its rows (channel_rows), in the lock's channel order.

    Returns:
        Sorted by (query_id, article_idx); a channel's rank and score are null where it did
        not return the pair (filled with NaN by base_columns).
    """
    keys = [QUERY_ID, ARTICLE_IDX]
    union: pl.DataFrame | None = None
    for rows in parts.values():
        union = rows if union is None else union.join(rows, on=keys, how="full", coalesce=True)
    if union is None:
        raise ValueError("no channel's rows")
    return union.sort(keys)


def depth_expression(depths: Sequence[LockDepth]) -> pl.Expr:
    """The depth of a pair (see the module docstring); null if no depth holds it."""
    expression = pl.lit(None, dtype=pl.Int16)
    # From the deepest to the shallowest, so the shallowest depth that holds the pair wins.
    for depth in reversed(depths):
        held = [pl.col(rank_column(channel)) <= quota for channel, quota in depth.quotas.items()]
        inside = pl.any_horizontal([condition.fill_null(False) for condition in held])
        expression = (
            pl.when(inside).then(pl.lit(depth.budget, dtype=pl.Int16)).otherwise(expression)
        )
    return expression.alias(DEPTH)


def rrf_expression(channels: Sequence[str], k: int) -> pl.Expr:
    """rrf_score: 1 / (k + rank) over the channels that return the pair, in `channels` order."""
    total = pl.lit(0.0, dtype=pl.Float64)
    for channel in channels:
        term = 1.0 / (k + pl.col(rank_column(channel)).cast(pl.Float64))
        # Adding an exact 0.0 for an absent channel leaves the float64 sum unchanged.
        total = total + term.fill_null(0.0)
    return total.cast(pl.Float32).alias(RRF_SCORE)


def base_columns(
    union: pl.DataFrame, channels: Sequence[str], depths: Sequence[LockDepth], k: int
) -> pl.DataFrame:
    """The union's rows with depth, n_channels, best_rank and rrf_score, absent values NaN.

    Raises:
        ValueError: If a pair is held by no depth (a rank above every quota of its channel).
    """
    ranks = [pl.col(rank_column(channel)) for channel in channels]
    with_base = union.with_columns(
        depth_expression(depths),
        pl.sum_horizontal([rank.is_not_null() for rank in ranks])
        .cast(pl.Float32)
        .alias(N_CHANNELS),
        pl.min_horizontal(ranks).cast(pl.Float32).alias(BEST_RANK),
        rrf_expression(channels, k),
    )
    if with_base[DEPTH].null_count() > 0:
        raise ValueError("a pair of the frozen candidates is above the lock's deepest quotas")
    channel_columns = [name for c in channels for name in (rank_column(c), score_column(c))]
    return with_base.with_columns(pl.col(channel_columns).fill_null(float("nan")))
