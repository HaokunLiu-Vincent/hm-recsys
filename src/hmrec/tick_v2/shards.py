"""The customers and shards of a full-customer tick (docs/mlops_v2.md §5; v2-s6-m2).

A full-customer state names a customer list (configs/v2/tick.yaml, modes.full-customer):

    all     every customer of the customer map (customer_idx 0 .. n - 1): the pipeline's
    smoke   the customers of a frozen query list (stage 5 m0's T4 buyers, read as a file; no
            label is read): the smoke's, which runs the same code on a small list

The list, sorted by customer_idx, is cut into shards of `size` in that order (the last holds the
rest), as v2-s5-m2 cut every customer into K01 ... K18. A shard is a week of its own for stage 5's
code (hmrec.tick_v2.view.shard_view): its query list is EVERY customer of the shard, with
query_id = base + customer_idx in customer_idx order (the bases of v2-s5-m2, so a shard's files
compare with v2-s5-m2's by query), and the columns and dtypes of a week's query list
(hmrec.data.queries.QUERIES_SCHEMA). This is v2-s5-m2's query_list (hmrec.kaggle.weeks), written
again here because the tick may not import hmrec.kaggle.

o1-base writes the shards' table results/shards.csv of the work state once: one row per shard
(first and last customer_idx, customers, customers with R5 factors, first and last query_id).

This module imports neither torch nor lightgbm.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.data.folds import Fold
from hmrec.data.queries import ANCHOR, CUSTOMER_IDX, FOLD, QUERIES_SCHEMA, QUERY_ID
from hmrec.frozen_candidates.lock import RecallLock
from hmrec.frozen_candidates.steps import QUERIES_STEP, R5_FACTORS_STEP, week_steps
from hmrec.tick_v2.settings import CustomerList, file_sha256

SHARDS_TABLE = "shards.csv"
# The steps of a shard's pre-ranking sources and table (v2-s5-m2's WEEK_STEPS): no samples.
TABLE_STEPS = ("r12_vectors", "r4_source", "lookups", "table")
SHARD_COLUMNS = (
    "shard",
    "first_customer_idx",
    "last_customer_idx",
    "customers",
    "customers_with_r5_factors",
    "query_id_first",
    "query_id_last",
)


def shard_candidate_steps(lock: RecallLock) -> list[str]:
    """A shard's candidate steps: R6's vectors, then the lock's channels.

    The query list and R5's rows are o1-base's, so their steps are not a shard's.
    """
    done_by_base = (QUERIES_STEP, R5_FACTORS_STEP)
    return [step for step in week_steps(lock) if step not in done_by_base]


def map_customers(indexes: np.ndarray, expected: int) -> np.ndarray:
    """Every customer of the customer map, int32 [n] = 0 .. n - 1.

    Args:
        indexes: The map's customer_idx column (read through scan_processed_parquet).
        expected: The config's count.

    Raises:
        ValueError: If the map's customer_idx are not exactly 0 .. expected - 1.
    """
    expected_indexes = np.arange(expected, dtype=np.int64)
    if not np.array_equal(np.sort(indexes.astype(np.int64)), expected_indexes):
        raise ValueError(f"the customer map is not customer_idx 0 .. {expected - 1}")
    return expected_indexes.astype(np.int32)


def frozen_customers(queries_file: Path, expected: int) -> np.ndarray:
    """The customers of a frozen query list, int32 [n] sorted, after its record's sha256 check.

    The record is the step's file record beside it (<stem>.json, its "sha256").

    Raises:
        ValueError: If the file differs from its record, a customer repeats, or the count is not
            the config's.
    """
    record = json.loads(queries_file.with_name(f"{queries_file.stem}.json").read_text("utf-8"))
    if file_sha256(queries_file) != str(record["sha256"]):
        raise ValueError(f"{queries_file.name} differs from its record")
    customers = np.sort(pl.read_parquet(queries_file, columns=[CUSTOMER_IDX])[CUSTOMER_IDX])
    array = np.asarray(customers, dtype=np.int32)
    if np.unique(array).size != array.size or array.size != expected:
        raise ValueError(f"{queries_file.name}: {array.size} customers, expected {expected}")
    return array


def shard_customers(
    customers: np.ndarray, listed: CustomerList, names: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Each shard's customers, int32 [n_s], in order: consecutive slices of the sorted list.

    Raises:
        ValueError: If the list's size is not the config's, or the names are not one per shard.
    """
    if customers.size != listed.customers:
        raise ValueError(f"the list holds {customers.size} customers, not {listed.customers}")
    bounds = listed.shard_bounds()
    if len(bounds) != len(names):
        raise ValueError(f"{len(bounds)} shards, {len(names)} names")
    return {name: customers[start:end] for name, (start, end) in zip(names, bounds, strict=True)}


def query_list(customers: np.ndarray, fold: Fold, base: int) -> pl.DataFrame:
    """The query list of every given customer: query_id = base + customer_idx, sorted.

    Args:
        customers: int32 [n], distinct customer_idx.
        fold: The week (a shard, or the tick's week).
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


def shard_row(shard: str, customers: np.ndarray, with_factors: int, base: int) -> dict[str, str]:
    """A shard's row of the shards' table."""
    return {
        "shard": shard,
        "first_customer_idx": str(int(customers[0])),
        "last_customer_idx": str(int(customers[-1])),
        "customers": str(customers.size),
        "customers_with_r5_factors": str(with_factors),
        "query_id_first": str(base + int(customers[0])),
        "query_id_last": str(base + int(customers[-1])),
    }


def shards_table_file(work_root: Path) -> Path:
    """{work state}/results/shards.csv."""
    return work_root / "results" / SHARDS_TABLE
