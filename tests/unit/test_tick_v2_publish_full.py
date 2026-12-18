"""o8-publish's checks and fields of a full-customer release (v2-s6-m2; §8, §9.1; publish_full).

A made-up work state of the T4 tick with two shards, S01 (customers 0, 1, 2) and S02 (customers 3,
4), query base 170,000,000, built by the real writers (tick_v2_example.py): the query lists by
o1-base's writer, the shards' table by write_once with shard_row, every folder by commit_folder.

    r5         the fit search/T4/r5_factors records the fold T4; each shard's R5 rows record the
               sha256 of the fit's record (consistency check 4)
    partition  the shards' query lists, in shard order, are the week's (check 6)
    manifest   each shard's customer range and its Top-12 records' sha256; the window's samples by
               key and record sha256; the ranker's sha256; the models' record sha256

The view holds only what these functions read: the tick's week, the work state's paths, the
window, and where each window week's samples lie (the bootstrap state here).
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import polars as pl
from tick_v2_example import (
    IDENTITY,
    PIPELINE,
    T3,
    T4,
    K,
    commit,
    pipeline_state,
    publish_release,
    settings_with_anchors,
    state_paths,
    tick_and_publish,
    write_queries,
    write_shards_table,
)

from hmrec.paths import RecallDiagnosisPaths
from hmrec.tick_v2.guard import decide
from hmrec.tick_v2.pointer import Who, withdraw
from hmrec.tick_v2.publish import check_week_after, release_state
from hmrec.tick_v2.publish_full import (
    check_partition,
    check_r5_full,
    model_records,
    ranker_sha256,
    record_sha256,
    shard_entries,
    training_windows,
)
from hmrec.tick_v2.serving_form import blend_sha256
from hmrec.tick_v2.settings import file_sha256
from hmrec.tick_v2.view import TickView

BASE = 170_000_000
SHARDS = {"S01": (0, 1, 2), "S02": (3, 4)}
WINDOW = ("V4", "T1", "T2", "T3")
WORK = "s6m2-pipeline-20200916-a1"
PART = "part-00000.parquet"


def part(value: int = 1) -> pl.DataFrame:
    """A made-up part of any folder."""
    return pl.DataFrame({"query_id": pl.Series([BASE], dtype=pl.Int32), "value": [value]})


def view_of(tmp_path: Path) -> TickView:
    """The parts of the T4 tick's view the functions read (see the module docstring)."""
    work, boot = state_paths(tmp_path, WORK), state_paths(tmp_path, "s6m2-pipeline-boot")
    view = SimpleNamespace(
        tick=SimpleNamespace(week="T4", anchor=T4), paths=work,
        settings=SimpleNamespace(windows={"T4": WINDOW}), week_state=lambda week: boot,
    )  # fmt: skip
    return cast(TickView, view)


def work_of(view: TickView) -> RecallDiagnosisPaths:
    """The view's work state."""
    return view.paths


def with_r5(view: TickView, fold: str = "T4", shard_sha: str = "") -> str:
    """The fit and each shard's R5 rows; the sha256 of the fit's record."""
    work = work_of(view)
    fit = commit(work.search_week_dir("T4") / "r5_factors", {PART: part()}, {"fold": fold})
    fit_sha = record_sha256(fit)
    for shard in SHARDS:
        commit(work.search_week_dir(shard) / "r5_factors", {PART: part()},
               {"fold": shard, "fit_record_sha256": shard_sha or fit_sha})  # fmt: skip
    return fit_sha


def test_a_releases_state_follows_its_state_and_its_served_order() -> None:
    assert release_state(True, "blend") == "published"
    assert release_state(True, "lightgbm") == "degraded"
    assert release_state(False, "blend") == release_state(False, "lightgbm") == "rehearsal"


def test_check_4_every_shard_reads_the_one_fit(tmp_path: Path) -> None:
    view = view_of(tmp_path)
    fit_sha = with_r5(view)
    check = check_r5_full(view, tuple(SHARDS))
    assert check.passed and fit_sha[:12] in check.detail
    other = view_of(tmp_path / "other")
    with_r5(other, shard_sha="0" * 64)
    refused = check_r5_full(other, tuple(SHARDS))
    assert not refused.passed and "S01's R5 rows" in refused.detail
    wrong_fold = view_of(tmp_path / "fold")
    with_r5(wrong_fold, fold="T3")
    assert "the fit's fold is T3" in check_r5_full(wrong_fold, tuple(SHARDS)).detail


def test_check_6_the_shards_partition_the_weeks_list(tmp_path: Path) -> None:
    view = view_of(tmp_path)
    work = work_of(view)
    write_queries(work, "T4", [0, 1, 2, 3, 4], BASE)
    for shard, customers in SHARDS.items():
        write_queries(work, shard, customers, BASE)
    check = check_partition(view, ("S01", "S02"))
    assert check.passed and check.detail == "2 shards hold 5 customers; the week's list 5"
    assert not check_partition(view, ("S02", "S01")).passed  # out of order
    assert not check_partition(view, ("S01",)).passed  # customers 3 and 4 are missing


def test_the_manifests_shards_windows_and_models(tmp_path: Path) -> None:
    view = view_of(tmp_path)
    work = work_of(view)
    write_shards_table(work, SHARDS, BASE)
    for shard in SHARDS:
        for order in ("top12-blend", "top12-lightgbm-alone"):
            commit(work.final_test_dir(order, shard), {PART: part()}, {"week": shard})
    entries = shard_entries(view, "blend", tuple(SHARDS))
    ranges = [
        (
            entry["shard"],
            entry["first_customer_idx"],
            entry["last_customer_idx"],
            entry["customers"],
        )
        for entry in entries
    ]
    assert ranges == [("S01", 0, 2, 3), ("S02", 3, 4, 2)]
    blend_record = work.final_test_dir("top12-blend", "S01").with_name("S01.json")
    alone_record = work.final_test_dir("top12-lightgbm-alone", "S01").with_name("S01.json")
    assert entries[0]["served_top12_record_sha256"] == file_sha256(blend_record)
    assert entries[0]["lightgbm_alone_record_sha256"] == file_sha256(alone_record)
    degraded = shard_entries(view, "lightgbm", tuple(SHARDS))[0]
    assert degraded["served_top12_record_sha256"] == file_sha256(alone_record)
    boot = state_paths(tmp_path, "s6m2-pipeline-boot")
    for week in WINDOW:
        commit(boot.prerank_output_dir(week, "samples"), {PART: part()}, {"fold": week})
        commit(boot.ranking_output_dir(week, "samples"), {PART: part()}, {"fold": week})
    windows = training_windows(view)["pre-ranker, S2-f1 and C"]
    assert [(row["week"], row["kind"]) for row in windows] == [
        (week, kind) for week in WINDOW for kind in ("prerank", "ranking")]  # fmt: skip
    assert windows[0] == {
        "week": "V4", "kind": "prerank",
        "samples": "states/s6m2-pipeline-boot/prerank/V4/samples",
        "record_sha256": file_sha256(boot.prerank_output_dir("V4", "samples").with_name(
            "samples.json")),
    }  # fmt: skip


def test_the_rankers_sha256_and_the_models_records(tmp_path: Path) -> None:
    view = view_of(tmp_path)
    work = work_of(view)
    lgb = commit(work.final_test_dir("lgb_model", "T4"), {"model.txt": b"trees"}, {"window": []})
    prerank = commit(work.prerank_search_dir("m0-models", "T4"), {"model.txt": b"p"}, {})
    lgb_sha = file_sha256(lgb / "model.txt")
    assert ranker_sha256(view, "lightgbm") == lgb_sha
    assert model_records(view) == {
        "prerank": record_sha256(prerank),
        "lightgbm": record_sha256(lgb),
    }
    dcn = commit(work.final_test_dir("dcn_model", "T4"), {"model.pt": b"weights"}, {})
    assert ranker_sha256(view, "blend") == blend_sha256(lgb_sha, file_sha256(dcn / "model.pt"))
    assert model_records(view)["dcnv2"] == record_sha256(dcn)


def test_publishing_moves_the_pointer_only_to_the_week_after(tmp_path: Path) -> None:
    three = settings_with_anchors((T3, T4, K))
    state = pipeline_state(tmp_path, PIPELINE)
    first = decide(three, PIPELINE, state, IDENTITY)
    assert check_week_after(state, first).passed  # the state's first tick: no earlier release
    publish_release(tmp_path, three, PIPELINE, first)
    t4 = tick_and_publish(tmp_path, three, PIPELINE)
    k_tick = decide(three, PIPELINE, state, IDENTITY)
    after = check_week_after(state, k_tick)
    assert after.passed and after.detail == "the latest earlier release 2020-09-16-a1: 7 days"
    withdraw(state, t4.release, "a made-up reason", Who("job-1", "b" * 40, False))
    gap = check_week_after(state, k_tick)  # T4's release withdrawn: the latest is T3's
    assert not gap.passed and gap.detail == "the latest earlier release 2020-09-09-a1: 14 days"
