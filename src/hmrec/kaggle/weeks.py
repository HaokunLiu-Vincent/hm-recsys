"""The weeks of m2 that the fold manifest does not hold, and their query lists (v2-s5-m2).

docs/proposal.md §5.15. configs/fold_manifest.yaml is not edited: m2 builds VIEWS of it.

    K          the Kaggle week (anchor 2020-09-23, phase "K"), after T4: the week of K's models
               (the chains' update on T4 predicts K; R5's one fit; the training window T1-T4)
    K01..K18   a shard of K: the same anchor, its own query list (its customers). In the view
               of a shard, the shard alone follows T4, so for m0's code it is a week of its own
               whose week before is T4
    R01, R02   the rehearsal's shards: T4's anchor, the customers of K01 and K02, following T3
               (they replace T4 in their view)

Phase "K" (and the rehearsal's "R") is known to no label door, so every door refuses these
weeks; and no transaction of K exists in the data.

A query list here is EVERY customer of the shard, not who buys: query_id = base + customer_idx,
in customer_idx order, with the columns and dtypes of a week's query list
(hmrec.data.queries.QUERIES_SCHEMA). No label is read.

This module imports neither torch nor lightgbm.
"""

import numpy as np
import polars as pl

from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.queries import ANCHOR, CUSTOMER_IDX, FOLD, QUERIES_SCHEMA, QUERY_ID
from hmrec.kaggle.settings import KaggleSettings

REHEARSAL_PHASE = "R"


def after(manifest: FoldManifest, last: str, fold: Fold) -> FoldManifest:
    """The manifest's folds up to and including `last`, then `fold`.

    Raises:
        ValueError: If `fold` does not start after `last`'s label week.
    """
    names = list(manifest.names)
    kept = manifest.folds[: names.index(last) + 1]
    if fold.anchor <= kept[-1].label_end:
        raise ValueError(f"{fold.name} ({fold.anchor}) does not follow {last}")
    return FoldManifest(folds=(*kept, fold))


def k_fold(settings: KaggleSettings, name: str | None = None) -> Fold:
    """K, or a shard of K, as a fold (its label week is the days Kaggle scores)."""
    week = settings.week
    return Fold(name or week.name, week.phase, week.anchor, week.label_end)


def rehearsal_fold(settings: KaggleSettings, manifest: FoldManifest, name: str) -> Fold:
    """A rehearsal shard as a fold: T4's anchor and label end, phase "R"."""
    t4 = manifest.get(settings.week.window[-1])
    return Fold(name, REHEARSAL_PHASE, t4.anchor, t4.label_end)


def k_manifest(settings: KaggleSettings, manifest: FoldManifest) -> FoldManifest:
    """The view with K after T4 (the week of K's models)."""
    return after(manifest, settings.week.window[-1], k_fold(settings))


def shard_manifest(settings: KaggleSettings, manifest: FoldManifest, shard: str) -> FoldManifest:
    """The view of one shard: a K shard after T4, a rehearsal shard after T3.

    Raises:
        ValueError: For a name that is no shard.
    """
    settings.shard_range(shard)
    t4 = settings.week.window[-1]
    if shard in settings.rehearsal.shards:
        t3 = settings.week.window[-2]
        return after(manifest, t3, rehearsal_fold(settings, manifest, shard))
    return after(manifest, t4, k_fold(settings, shard))


def query_base(settings: KaggleSettings, shard: str) -> int:
    """The query_id of customer_idx 0 in the shard's week (K's base, or the rehearsal's)."""
    if shard in settings.rehearsal.shards:
        return settings.rehearsal.query_id_base
    return settings.week.query_id_base


def query_list(customers: np.ndarray, fold: Fold, base: int) -> pl.DataFrame:
    """The query list of every given customer: query_id = base + customer_idx, sorted.

    Args:
        customers: int32 [n], distinct customer_idx.
        fold: The week.
        base: The query_id of customer_idx 0.

    Returns:
        One row per customer: query_id (int32), fold, customer_idx (int32), anchor (date),
        sorted by query_id.

    Raises:
        ValueError: If a customer repeats, or a query_id would not fit int32.
    """
    unique = np.unique(customers)
    if unique.size != customers.size:
        raise ValueError(f"{fold.name}: a customer repeats in the query list")
    if unique.size and int(unique[-1]) + base >= 2**31:
        raise ValueError(f"{fold.name}: query ids from {base} do not fit int32")
    frame = pl.DataFrame({CUSTOMER_IDX: unique.astype(np.int32)})
    queries = frame.with_columns(
        (pl.lit(base, dtype=pl.Int64) + pl.col(CUSTOMER_IDX).cast(pl.Int64))
        .cast(QUERIES_SCHEMA[QUERY_ID], strict=True)
        .alias(QUERY_ID),
        pl.lit(fold.name).alias(FOLD),
        pl.lit(fold.anchor, dtype=pl.Date).alias(ANCHOR),
    ).select(QUERIES_SCHEMA.names())
    return queries.sort(QUERY_ID)


def shard_customers(settings: KaggleSettings, shard: str) -> np.ndarray:
    """The shard's customers, int32 [n]: customer_idx in its range (the sample's rows)."""
    first, end = settings.shard_range(shard)
    return np.arange(first, end, dtype=np.int32)


def customer_of(settings: KaggleSettings, shard: str, query_ids: np.ndarray) -> np.ndarray:
    """customer_idx of the shard's query ids (query_id - base), int32 [n]."""
    return (query_ids.astype(np.int64) - query_base(settings, shard)).astype(np.int32)
