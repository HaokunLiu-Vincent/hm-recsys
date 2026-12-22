"""c3-samples' move timed on a state of its own (v2-s6-m3, part F; hmrec.tick_v2.move_timing).

A made-up bucket: m2's T4 work state with two shards (the shards' table by o1-base's row writer,
each folder by commit_folder), and the K tick's work state, whose query list of the three buyers is
written by o1-base's own writer and whose buyers' view is made by the tick's own move. The buyers
are the customers 1, 2 and 3: consecutive, so that writer's ids (base + customer_idx) are also their
positions, as the buyers mode numbers them. The timing then moves the same rows into its own state;
every folder must come out equal.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from tick_v2_example import SETTINGS, commit, state_paths, write_queries, write_shards_table

from hmrec.csv_records import read_rows
from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.paths import RecallDiagnosisPaths, get_paths
from hmrec.r6_search.records import commit_folder
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.tick_v2.buyers_view import buyer_ids, move_closed_week
from hmrec.tick_v2.move_timing import (
    COLUMNS,
    TABLE,
    WHOLE,
    limit_minutes,
    read_move_timing,
    run_move_timing,
    time_move,
)

TIMING = read_move_timing(SETTINGS.raw)
BASE = SETTINGS.full.query_id_base["T4"]
SHARDS = {"S01": (0, 1, 2), "S02": (3, 4)}
BUYERS, WEEK_BASE = (1, 2, 3), 9000
MEASURED = "results/v2_s6_m3/state_records/s6m3-move/results/move_timing.csv"


def shard_rows(customers: tuple[int, ...]) -> pl.DataFrame:
    """One row per customer: query_id = the shards' base + c, article 10c."""
    return pl.DataFrame({
        "query_id": pl.Series([BASE + c for c in customers], dtype=pl.Int32),
        "article_idx": pl.Series([10 * c for c in customers], dtype=pl.Int32),
    })  # fmt: skip


def write_states(tmp_path: Path) -> tuple[RecallDiagnosisPaths, RecallDiagnosisPaths]:
    """(the timing state's paths, the K tick's work state with its committed buyers' view)."""
    closed = state_paths(tmp_path, TIMING.closed)
    write_shards_table(closed, SHARDS, BASE)
    channels = list(load_recall_lock(closed.recall_lock_file).quotas)
    for shard, customers in SHARDS.items():
        folders = [closed.search_week_dir(shard) / channel for channel in channels]
        folders += [closed.prerank_output_dir(shard, "table"),
                    closed.prerank_search_dir("m0-panels", shard),
                    closed.ranking_output_dir(shard, "wide"),
                    closed.final_test_dir("top12-blend", shard)]  # fmt: skip
        for folder in folders:
            commit(folder, {"part-00000.parquet": shard_rows(customers)}, {"week": shard})
    reference = state_paths(tmp_path, TIMING.reference)
    write_queries(reference, "T4", BUYERS, WEEK_BASE)
    return state_paths(tmp_path, TIMING.state), reference


def make_reference(tmp_path: Path) -> tuple[RecallDiagnosisPaths, RecallDiagnosisPaths]:
    """The two states, the reference's folders moved by the tick's own move (as the K tick did)."""
    timing_paths, reference = write_states(tmp_path)
    closed = state_paths(tmp_path, TIMING.closed)
    ids = buyer_ids(read_week_queries(reference, "T4"), BASE, 5000)
    shards = [("S01", BASE + 2), ("S02", BASE + 4)]
    channels = list(load_recall_lock(closed.recall_lock_file).quotas)
    move_closed_week(closed, (reference, "k-run"), ("T4", channels), shards, ids, 2)
    return timing_paths, reference


def test_the_limit_is_three_times_the_measured_time_rounded_up_to_a_minute() -> None:
    # 3 x (300 + 147.2) s = 1341.6 s = 22.36 minutes -> 23.
    assert (TIMING.samples_seconds, TIMING.limit_factor) == (147.2, 3.0)
    assert limit_minutes(300.0, TIMING) == 23
    # 3 x (252.8 + 147.2) s = 1200 s: exactly 20 minutes stays 20.
    assert limit_minutes(252.8, TIMING) == 20


def test_the_configs_limit_and_planned_minutes_are_the_measured_ones() -> None:
    # The table the timing's job wrote on 2026-12-22: 421.15 s for the whole move. So
    # 3 x (421.15 + 147.2) s = 28.4 minutes -> 29, and (421.15 + 147.2) s = 9.47 minutes planned.
    table = get_paths().project_root / MEASURED
    rows = read_rows(table, COLUMNS)
    whole = rows[-1]
    assert whole["folder"] == WHOLE and {row["equal"] for row in rows} == {"yes"}
    seconds = float(whole["seconds"])
    limit = SETTINGS.tasks["c3-samples"].timeout_minutes
    assert limit == limit_minutes(seconds, TIMING) == int(whole["limit_minutes"])
    planned = SETTINGS.raw["plan"]["lists"]["all"]["minutes"]["c3-samples"]
    assert planned == round((seconds + TIMING.samples_seconds) / 60, 1)
    assert float(whole["peak_memory_gb"]) < float(whole["memory_limit_gb"])


def test_every_folder_equals_the_k_ticks_and_is_timed(tmp_path: Path) -> None:
    paths, _ = make_reference(tmp_path)
    rows = time_move(paths, SETTINGS, TIMING, "timing-run", 25.0)
    names = [row["folder"] for row in rows]
    # Six channels, the table, the panel, the wide table, the one order the release made.
    assert len(rows) == 11 and names[6:] == ["table", "panel", "wide", "top12-blend", WHOLE]
    assert {row["equal"] for row in rows} == {"yes"}
    # Each folder moved the rows of the buyers 1, 2 and 3 out of two shards.
    assert {(row["shards"], row["buyers"], row["rows"]) for row in rows[:-1]} == {("2", "3", "3")}
    whole = rows[-1]
    assert int(whole["rows"]) == 30 and float(whole["seconds"]) > 0
    assert whole["limit_minutes"] == str(limit_minutes(float(whole["seconds"]), TIMING))
    assert int(whole["bytes_read"]) == sum(int(row["bytes_read"]) for row in rows[:-1])
    # The peak of this test process, against the memory line; a folder has none of its own.
    assert whole["memory_limit_gb"] == "25.0" and 0 < float(whole["peak_memory_gb"]) < 25
    assert {(row["peak_memory_gb"], row["memory_limit_gb"]) for row in rows[:-1]} == {("", "")}


def test_a_folder_that_differs_is_a_failed_row(tmp_path: Path) -> None:
    paths, reference = make_reference(tmp_path)
    table = reference.prerank_output_dir("T4", "table")
    table.with_name("table.json").unlink()
    changed = pl.read_parquet(table / "part-00000.parquet").with_columns(article_idx=pl.lit(7))
    (table / "part-00000.parquet").unlink()
    table.rmdir()
    staged = tmp_path / "changed"
    staged.mkdir()
    changed.write_parquet(staged / "part-00000.parquet")
    commit_folder(staged, table, {"week": "T4"})
    timed = time_move(paths, SETTINGS, TIMING, "run", 25.0)
    rows = {row["folder"]: row["equal"] for row in timed}
    assert rows["table"] == "no" and rows["wide"] == "yes" and rows[WHOLE] == "no"


def test_the_job_runs_on_its_own_state_only_and_writes_its_table_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, _ = make_reference(tmp_path)

    class Process:
        """The two fields of the v2 process the job reads: its paths, its memory line."""

        def __init__(self, state: RecallDiagnosisPaths) -> None:
            self.paths = state
            self.base = SimpleNamespace(memory=SimpleNamespace(limit_gb=25.0))

    monkeypatch.setattr("hmrec.tick_v2.move_timing.load_v2_process",
                        lambda project, environment: Process(paths))  # fmt: skip
    assert run_move_timing(paths, {}) == 0
    rows = read_rows(paths.state_root / "results" / TABLE, COLUMNS)
    assert rows[-1]["folder"] == WHOLE and int(rows[-1]["limit_minutes"]) >= 8
    assert rows[-1]["memory_limit_gb"] == "25.0"
    other = replace(paths, state_root=paths.other_state_root("states/s6m2-pipeline"))
    monkeypatch.setattr("hmrec.tick_v2.move_timing.load_v2_process",
                        lambda project, environment: Process(other))  # fmt: skip
    with pytest.raises(ValueError, match="runs on states/s6m3-move"):
        run_move_timing(paths, {})
