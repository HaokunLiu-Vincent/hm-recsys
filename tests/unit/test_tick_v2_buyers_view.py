"""The buyers' view of a closed full-customer week (v2-s6-m2; docs/mlops_v2.md §7; buyers_view).

Two shards of the closed week, their folders committed with stage 2-5's commit_folder:

    S01   customers 0 1 2 3 4   query ids 1000 ... 1004 (shard base 1000 + customer_idx)
          part-00000: customers 0, 1, 2      part-00001: customers 3, 4
    S02   customers 5 6 7 8 9   query ids 1005 ... 1009, one part

Every customer c has two rows: articles 10c and 10c + 1 at ranks 1 and 2. The week's buyers are
the customers 1, 3, 4, 6 and 9; the door numbers them by their position in customer_idx order
from the week's base 70000, so their buyers-mode ids are 70000, 70001, 70002, 70003, 70004. With
two queries per part (the buyers mode's chunk size here), the moved folder must be, by hand:

    part-00000   customer 1 (70000: 10, 11), customer 3 (70001: 30, 31)       both from S01
    part-00001   customer 4 (70002: 40, 41), customer 6 (70003: 60, 61)       S01, then S02
    part-00002   customer 9 (70004: 90, 91)                                     S02

A folder where the buyers 4 and 6 have no row gets an empty part-00001 with the parts' schema.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from tick_v2_example import commit, state_paths

from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.tick_v2.buyers_view import (
    BuyerIds,
    ShardFolder,
    buyer_ids,
    closed_week_folders,
    complete_chunks,
    move_closed_week,
    move_folder,
    moved_rows,
)
from hmrec.union_search.parts import part_files

SHARD_BASE, WEEK_BASE, CHUNK = 1000, 70000, 2
SHARDS = {"S01": ((0, 1, 2), (3, 4)), "S02": ((5, 6, 7, 8, 9),)}  # each shard's parts
BUYERS = (1, 3, 4, 6, 9)
LAST_QUERY_ID = {"S01": 1004, "S02": 1009}


def rows_of(customers: tuple[int, ...], base: int = SHARD_BASE) -> pl.DataFrame:
    """Two rows per customer: query_id = base + c, articles 10c and 10c + 1 at ranks 1, 2."""
    return pl.DataFrame({
        "query_id": pl.Series([base + c for c in customers for _ in (1, 2)], dtype=pl.Int32),
        "article_idx": pl.Series([10 * c + j for c in customers for j in (0, 1)], dtype=pl.Int32),
        "rank": pl.Series([rank for _ in customers for rank in (1, 2)], dtype=pl.Int16),
        "score": pl.Series([0.5 * c for c in customers for _ in (1, 2)], dtype=pl.Float32),
    })  # fmt: skip


def buyers_rows(customers: tuple[int, ...]) -> pl.DataFrame:
    """The rows the buyers' view must hold for these buyers: their buyers-mode ids."""
    frame = rows_of(customers)
    ids = {SHARD_BASE + c: WEEK_BASE + BUYERS.index(c) for c in customers}
    return frame.with_columns(pl.col("query_id").replace_strict(ids, return_dtype=pl.Int32))


def the_ids() -> BuyerIds:
    """The buyers' move, from the door's query list (buyers-mode ids by position)."""
    door = pl.DataFrame({
        "query_id": pl.Series([WEEK_BASE + position for position in range(5)], dtype=pl.Int32),
        "customer_idx": pl.Series(BUYERS, dtype=pl.Int32),
    })  # fmt: skip
    return buyer_ids(door.reverse(), SHARD_BASE, CHUNK)  # any row order: sorted by customer_idx


def shard_folder(
    paths: RecallDiagnosisPaths, shard: str, folder: Path, without: tuple[int, ...] = ()
) -> ShardFolder:
    """A shard's committed folder (its parts as SHARDS says, without some customers' rows)."""
    parts = {}
    for chunk, customers in enumerate(SHARDS[shard]):
        kept = tuple(c for c in customers if c not in without)
        parts[f"part-{chunk:05d}.parquet"] = rows_of(kept)
    commit(folder, parts, {"fold": shard, "step": "r1_popularity", "run_id": "o5-run"})
    key = folder.relative_to(paths.state_root.parent.parent).as_posix()
    return ShardFolder(folder, LAST_QUERY_ID[shard], key)


def test_the_buyers_ids_move_in_customer_order() -> None:
    ids = the_ids()
    assert ids.shard_ids.tolist() == [1001, 1003, 1004, 1006, 1009]
    assert ids.buyer_ids.tolist() == [70000, 70001, 70002, 70003, 70004]
    assert ids.chunks == 3  # 5 buyers in parts of 2
    assert ids.chunk_of(np.array([70000, 70001, 70002, 70004])).tolist() == [0, 0, 1, 2]
    wrong = pl.DataFrame({"query_id": pl.Series([70001, 70000], dtype=pl.Int32),
                          "customer_idx": pl.Series([1, 3], dtype=pl.Int32)})  # fmt: skip
    with pytest.raises(ValueError, match="not their positions in customer_idx order"):
        buyer_ids(wrong, SHARD_BASE, CHUNK)


def test_a_part_is_complete_once_every_buyer_of_it_was_read() -> None:
    ids = the_ids()
    # Buyers' shard ids 1001 1003 1004 1006 1009: up to 1004 three are read, so one whole part.
    assert complete_chunks(ids, 999) == 0
    assert complete_chunks(ids, 1004) == 1
    assert complete_chunks(ids, 1006) == 2
    assert complete_chunks(ids, 1009) == 3


def test_moved_rows_keep_only_buyers_with_their_new_ids() -> None:
    moved = moved_rows(rows_of((0, 1, 2)), the_ids())
    assert moved.equals(buyers_rows((1,)))
    assert moved.schema["query_id"] == pl.Int32
    # 1007 and 1008 fall between buyers, 1012 after the last one: none is a buyer.
    assert moved_rows(rows_of((7, 8, 12)), the_ids()).height == 0


def test_the_moved_folder_holds_exactly_the_buyers_rows_in_their_parts(tmp_path: Path) -> None:
    paths = state_paths(tmp_path, "s6m2-pipeline-20200916-a1")
    sources = [shard_folder(paths, shard, paths.search_week_dir(shard) / "r1_popularity")
               for shard in SHARDS]  # fmt: skip
    own = state_paths(tmp_path, "s6m2-pipeline-20200923-a1")
    target, staging = own.search_week_dir("T4") / "r1_popularity", tmp_path / "staging"
    staging.mkdir()
    record = move_folder(sources, target, staging, the_ids(), 2)
    parts = part_files(verified_folder(target))
    assert [path.name for path in parts] == [f"part-{chunk:05d}.parquet" for chunk in range(3)]
    expected = (buyers_rows((1, 3)), buyers_rows((4, 6)), buyers_rows((9,)))
    for path, rows in zip(parts, expected, strict=True):
        assert pl.read_parquet(path).equals(rows)
    assert record["moved_from"] == [
        "states/s6m2-pipeline-20200916-a1/search/S01/r1_popularity",
        "states/s6m2-pipeline-20200916-a1/search/S02/r1_popularity",
    ]
    assert (record["buyers"], record["rows"]) == (5, 10)
    # What was read: each of the three shard files once (v2-s6-m3), and by how many readers.
    sizes = [path.stat().st_size for source in sources for path in source.folder.iterdir()]
    assert (record["bytes_read"], record["readers"]) == (sum(sizes), 2) and len(sizes) == 3
    # The first shard's fields stay (but its run and files); the files are the moved parts'.
    assert (record["step"], "run_id" in record) == ("r1_popularity", False)
    assert sorted(record["files"]) == [path.name for path in parts]
    assert output_record(target) == record


def test_a_part_without_rows_is_written_empty_with_the_schema(tmp_path: Path) -> None:
    paths = state_paths(tmp_path, "s6m2-pipeline-20200916-a1")
    sources = [shard_folder(paths, shard, paths.search_week_dir(shard) / "r2_repurchase",
                            without=(4, 6)) for shard in SHARDS]  # fmt: skip
    target, staging = tmp_path / "moved" / "r2_repurchase", tmp_path / "staging"
    staging.mkdir()
    record = move_folder(sources, target, staging, the_ids(), 2)
    empty = pl.read_parquet(target / "part-00001.parquet")
    assert empty.height == 0 and empty.schema == rows_of((1,)).schema
    assert pl.read_parquet(target / "part-00000.parquet").equals(buyers_rows((1, 3)))
    assert pl.read_parquet(target / "part-00002.parquet").equals(buyers_rows((9,)))
    assert record["rows"] == 6


def test_a_source_that_differs_from_its_record_is_refused(tmp_path: Path) -> None:
    paths = state_paths(tmp_path, "s6m2-pipeline-20200916-a1")
    sources = [shard_folder(paths, shard, paths.search_week_dir(shard) / "r1_popularity")
               for shard in SHARDS]  # fmt: skip
    changed = sources[1].folder / "part-00000.parquet"
    rows_of((5, 6, 7, 8)).write_parquet(changed)  # customer 9's rows are lost
    target, staging = tmp_path / "moved" / "r1_popularity", tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(ValueError, match="the files differ from their record"):
        move_folder(sources, target, staging, the_ids(), 2)
    assert not target.with_name("r1_popularity.json").exists()
    with pytest.raises(ValueError, match="no shard folder"):
        move_folder([], target, staging, the_ids(), 2)


def test_the_closed_week_moves_once_into_the_closing_ticks_work_state(tmp_path: Path) -> None:
    closed = state_paths(tmp_path, "s6m2-pipeline-20200916-a1")
    own = state_paths(tmp_path, "s6m2-pipeline-20200923-a1")
    kinds = {
        "search": lambda paths, week: paths.search_week_dir(week) / "r1_popularity",
        "table": lambda paths, week: paths.prerank_output_dir(week, "table"),
        "panel": lambda paths, week: paths.prerank_search_dir("m0-panels", week),
        "wide": lambda paths, week: paths.ranking_output_dir(week, "wide"),
        "blend": lambda paths, week: paths.final_test_dir("top12-blend", week),
        "alone": lambda paths, week: paths.final_test_dir("top12-lightgbm-alone", week),
    }
    for folder in kinds.values():
        for shard in SHARDS:
            shard_folder(closed, shard, folder(closed, shard))
    shards = [(shard, LAST_QUERY_ID[shard]) for shard in SHARDS]
    targets = move_closed_week(closed, (own, "c3-run"), ("T4", ("r1_popularity",)), shards,
                               the_ids(), 3)  # fmt: skip
    # The orders are those the release made (S01 holds no top12-lightgbm: it is not moved).
    folders = [target.folder for target in targets]
    assert folders == [folder(own, "T4") for folder in kinds.values()]
    assert all(target.seconds > 0 for target in targets)
    assert not own.final_test_dir("top12-lightgbm", "T4").exists()
    for target in folders:
        moved = pl.concat([pl.read_parquet(path) for path in part_files(target)])
        assert moved.equals(buyers_rows(BUYERS))
    before = {path: path.read_bytes() for path in own.state_root.rglob("*") if path.is_file()}
    again = move_closed_week(closed, (own, "c3-run-2"), ("T4", ("r1_popularity",)), shards,
                             the_ids(), 3)  # fmt: skip
    after = {path: path.read_bytes() for path in own.state_root.rglob("*") if path.is_file()}
    # The second try moves nothing: every folder is found committed, and took no time.
    assert [(target.folder, target.seconds) for target in again] == [
        (path, 0.0) for path in folders
    ]
    assert after == before


def test_a_degraded_weeks_other_orders_are_not_moved(tmp_path: Path) -> None:
    closed = state_paths(tmp_path, "s6m2-pipeline-20200916-a1")
    # o6-dcn finished in S01 and stopped in S02 after two of its orders; the release served the
    # LightGBM order both shards have in a folder of its own.
    orders = {"S01": ("blend", "lightgbm", "dcnv2", "prerank", "rrf", "lightgbm-alone"),
              "S02": ("prerank", "rrf", "lightgbm-alone")}  # fmt: skip
    for shard, made in orders.items():
        for order in made:
            shard_folder(closed, shard, closed.final_test_dir(f"top12-{order}", shard))
    kinds = closed_week_folders(("r1_popularity",), closed, ("S01", "S02"))
    assert set(kinds) == {"channel-r1_popularity", "table", "panel", "wide",
                          "top12-prerank", "top12-rrf", "top12-lightgbm-alone"}  # fmt: skip
