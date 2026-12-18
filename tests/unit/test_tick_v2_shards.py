"""The customers and shards of a full-customer tick (v2-s6-m2; docs/mlops_v2.md §5; tick_v2.shards).

A shard's query list holds every customer of the shard with query_id = base + customer_idx, sorted,
in the columns and dtypes of a week's query list. The expected ids are that sum, by hand. A frozen
list (the smoke's) is read only after its record's sha256 check; it is written here by o1-base's
own writer (tick_v2_example.write_queries).
"""

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from tick_v2_example import state_paths, write_queries

from hmrec.data.folds import Fold
from hmrec.data.queries import QUERIES_SCHEMA
from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.paths import get_paths
from hmrec.recall_search.records import write_record
from hmrec.tick_v2.settings import CustomerList, file_sha256
from hmrec.tick_v2.shards import (
    TABLE_STEPS,
    frozen_customers,
    map_customers,
    query_list,
    shard_candidate_steps,
    shard_customers,
    shard_row,
)

SHARD = Fold("S01", "S", date(2020, 9, 23), date(2020, 9, 29))


def test_a_query_list_is_every_customer_with_base_plus_its_index() -> None:
    queries = query_list(np.array([9, 2, 5], dtype=np.int32), SHARD, 160_000_000)
    assert queries.schema == QUERIES_SCHEMA
    assert queries["customer_idx"].to_list() == [2, 5, 9]
    assert queries["query_id"].to_list() == [160_000_002, 160_000_005, 160_000_009]
    assert set(queries["fold"].to_list()) == {"S01"}
    assert set(queries["anchor"].to_list()) == {date(2020, 9, 23)}


def test_a_repeated_customer_or_an_id_past_int32_is_refused() -> None:
    with pytest.raises(ValueError, match="a customer repeats"):
        query_list(np.array([2, 5, 2], dtype=np.int32), SHARD, 0)
    # 2**31 - 5 + 9 does not fit int32 (its largest value is 2**31 - 1).
    with pytest.raises(ValueError, match="do not fit int32"):
        query_list(np.array([1, 9], dtype=np.int32), SHARD, 2**31 - 5)
    assert query_list(np.array([1, 4], dtype=np.int32), SHARD, 2**31 - 5)["query_id"].max() == (
        2**31 - 1
    )


def test_the_map_must_be_every_index_once() -> None:
    every = map_customers(np.array([2, 0, 1], dtype=np.int32), 3)
    assert every.dtype == np.int32 and every.tolist() == [0, 1, 2]
    for wrong in ([0, 1, 3], [0, 1], [0, 1, 1]):
        with pytest.raises(ValueError, match="not customer_idx 0 .. 2"):
            map_customers(np.array(wrong, dtype=np.int32), 3)


def test_a_frozen_list_is_read_after_its_records_check(tmp_path: Path) -> None:
    paths = state_paths(tmp_path, "s5m0-test")
    write_queries(paths, "T4", [7, 3, 11], 170_000_000)
    file = paths.diagnosis_queries_file("T4")
    customers = frozen_customers(file, 3)
    assert customers.dtype == np.int32 and customers.tolist() == [3, 7, 11]
    with pytest.raises(ValueError, match="3 customers, expected 4"):
        frozen_customers(file, 4)
    file.write_bytes(file.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="differs from its record"):
        frozen_customers(file, 3)


def test_a_frozen_list_with_a_repeated_customer_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "recall" / "T4"
    folder.mkdir(parents=True)
    file = folder / "queries.parquet"
    pl.DataFrame({"customer_idx": pl.Series([3, 3, 7], dtype=pl.Int32)}).write_parquet(file)
    write_record(folder / "queries.json", {"sha256": file_sha256(file)})
    with pytest.raises(ValueError, match="expected 3"):
        frozen_customers(file, 3)


def test_the_shards_are_consecutive_slices_of_the_sorted_list() -> None:
    listed = CustomerList("seven", "", None, 7, 3, 3)
    customers = np.array([1, 4, 5, 8, 9, 12, 20], dtype=np.int32)
    shards = shard_customers(customers, listed, ("S01", "S02", "S03"))
    assert {name: part.tolist() for name, part in shards.items()} == {
        "S01": [1, 4, 5], "S02": [8, 9, 12], "S03": [20]}  # fmt: skip
    with pytest.raises(ValueError, match="holds 6 customers, not 7"):
        shard_customers(customers[:6], listed, ("S01", "S02", "S03"))
    with pytest.raises(ValueError, match="3 shards, 2 names"):
        shard_customers(customers, listed, ("S01", "S02"))
    assert shard_row("S02", shards["S02"], 2, 160_000_000) == {
        "shard": "S02", "first_customer_idx": "8", "last_customer_idx": "12", "customers": "3",
        "customers_with_r5_factors": "2", "query_id_first": "160000008",
        "query_id_last": "160000012",
    }  # fmt: skip


def test_a_shard_runs_the_locks_channels_but_not_o1_bases_steps() -> None:
    lock = load_recall_lock(get_paths().recall_lock_file)
    steps = shard_candidate_steps(lock)
    assert steps == ["r6v2_vectors", *lock.quotas]
    assert "queries" not in steps and "r5_factors" not in steps
    assert TABLE_STEPS == ("r12_vectors", "r4_source", "lookups", "table")
