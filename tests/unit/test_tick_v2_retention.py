"""Retention of a closed full-customer week (v2-s6-m2; docs/mlops_v2.md §13.1; tick_v2.retention).

A made-up pipeline state, built by the real writers (tick_v2_example.py): guard opens the T4 tick,
its work state gets two shards (the shards' table and the query lists by o1-base's writers, every
folder by commit_folder), o8-publish's writers publish it, guard opens the K tick and run_unit
records its two close tasks. The work state holds, for S01 and S02:

    listed   search/S/{r1_popularity, r5_factors, r6v2_vectors}, prerank/S/{table, lookups},
             prerank_search/m0-panels/S, ranking/S/wide, final_test/lgb_scores/S, and
             final_test/dcn_scores/S01 (S02 has none), each with its record S.json
    kept     recall/S/queries.parquet and its record, final_test/top12-*/S, the tick's R5 fit
             search/T4/r5_factors, the models, the week's samples, results/shards.csv

So the listing must be exactly the files of the "listed" folders and their records, by key.
"""

from datetime import date
from pathlib import Path

import polars as pl
import pytest
from tick_v2_example import (
    IDENTITY,
    PIPELINE,
    SETTINGS,
    SMOKE,
    T4,
    K,
    bucket_root,
    commit,
    finish_unit,
    pipeline_state,
    publish_release,
    state_paths,
    write_queries,
    write_shards_table,
)

from hmrec.csv_records import read_rows
from hmrec.paths import RecallDiagnosisPaths
from hmrec.tick_v2.guard import TickPlan, decide
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.retention import (
    LISTED,
    RETENTION_COLUMNS,
    delete,
    record,
    retention,
    week_release,
)
from hmrec.tick_v2.settings import parse_tick_settings
from hmrec.tick_v2.supersede import SupersedeRequest, supersede_attempt

BASE = 170_000_000
SHARDS = {"S01": (0, 1, 2), "S02": (3, 4)}
PART = "part-00000.parquet"


def part() -> pl.DataFrame:
    """A made-up part of any folder."""
    return pl.DataFrame({"query_id": pl.Series([BASE], dtype=pl.Int32), "value": [1.0]})


def listed_folders(work: RecallDiagnosisPaths, shard: str) -> dict[Path, str]:
    """The folders retention must list for one shard, with their kind."""
    folders = {
        work.search_week_dir(shard) / "r1_popularity": "search",
        work.search_week_dir(shard) / "r5_factors": "search",
        work.search_week_dir(shard) / "r6v2_vectors": "search",
        work.prerank_output_dir(shard, "table"): "prerank",
        work.prerank_output_dir(shard, "lookups"): "prerank",
        work.prerank_search_dir("m0-panels", shard): "panel",
        work.ranking_output_dir(shard, "wide"): "wide",
        work.final_test_dir("lgb_scores", shard): "lgb_scores",
    }
    if shard == "S01":
        folders[work.final_test_dir("dcn_scores", shard)] = "dcn_scores"
    return folders


def kept_folders(work: RecallDiagnosisPaths) -> list[Path]:
    """Folders of the week that retention must never list."""
    folders = [
        work.search_week_dir("T4") / "r5_factors",
        work.prerank_search_dir("m0-models", "T4"),
        work.prerank_output_dir("T4", "samples"),
        work.ranking_output_dir("T4", "samples"),
        work.final_test_dir("lgb_model", "T4"),
    ]
    return folders + [work.final_test_dir("top12-lightgbm-alone", shard) for shard in SHARDS]


def opened_t4(tmp_path: Path, name: str = PIPELINE) -> tuple[TickPlan, dict[str, str]]:
    """Open the T4 tick and give its work state its shards; the expected listing (key -> kind)."""
    plan = decide(SETTINGS, name, pipeline_state(tmp_path, name), IDENTITY)
    work = state_paths(tmp_path, plan.work_state)
    write_shards_table(work, SHARDS, BASE)
    expected = {}
    for shard, customers in SHARDS.items():
        write_queries(work, shard, customers, BASE)
        for folder, kind in listed_folders(work, shard).items():
            commit(folder, {PART: part()}, {"fold": shard})
            for path in (folder / PART, RecallDiagnosisPaths.r6_record_file(folder)):
                expected[path.relative_to(bucket_root(tmp_path)).as_posix()] = kind
    for folder in kept_folders(work):
        commit(folder, {PART: part()}, {"fold": folder.name})
    return plan, expected


def closed_t4(tmp_path: Path, name: str = PIPELINE) -> tuple[PipelineState, dict[str, str]]:
    """T4 published, then the K tick's c3-samples and c2-evaluate done: the week is closed."""
    plan, expected = opened_t4(tmp_path, name)
    publish_release(tmp_path, SETTINGS, name, plan)
    state = pipeline_state(tmp_path, name)
    closing = decide(SETTINGS, name, state, IDENTITY)
    assert closing.anchor == K
    for unit in ("c3-samples", "c2-evaluate"):
        finish_unit(state, closing, unit)
    return state, expected


def every_file(root: Path) -> set[Path]:
    """Every file below a folder."""
    return {path for path in root.rglob("*") if path.is_file()}


def test_it_lists_exactly_the_named_folders_and_deletes_nothing(tmp_path: Path) -> None:
    state, expected = closed_t4(tmp_path)
    before = every_file(bucket_root(tmp_path))
    plan = retention(SETTINGS, state_paths(tmp_path, PIPELINE), T4, "job-7")
    assert plan.release == "2020-09-16-a1"
    assert {file.key: file.kind for file in plan.files} == expected
    assert all(file.size == file.path.stat().st_size for file in plan.files)
    assert plan.table == state.results / "retention_2020-09-16.job-7.csv"
    record(plan.table, T4, plan.release, plan.files, LISTED)
    rows = read_rows(plan.table, RETENTION_COLUMNS)
    assert sorted(row["key"] for row in rows) == sorted(expected)
    assert {(row["anchor"], row["release"], row["action"]) for row in rows} == {
        ("2020-09-16", "2020-09-16-a1", LISTED)}  # fmt: skip
    assert every_file(bucket_root(tmp_path)) == before | {plan.table}
    with pytest.raises(FileExistsError, match="one table per run"):
        retention(SETTINGS, state_paths(tmp_path, PIPELINE), T4, "job-7")
    assert retention(SETTINGS, state_paths(tmp_path, PIPELINE), T4, "job-8").files == plan.files


def test_delete_removes_exactly_what_was_listed(tmp_path: Path) -> None:
    state, expected = closed_t4(tmp_path)
    before = every_file(bucket_root(tmp_path))
    plan = retention(SETTINGS, state_paths(tmp_path, PIPELINE), T4, "job-7")
    assert delete(plan.files) == sum(file.size for file in plan.files)
    after = every_file(bucket_root(tmp_path))
    gone = {path.relative_to(bucket_root(tmp_path)).as_posix() for path in before - after}
    assert gone == set(expected) and after <= before
    work = state_paths(tmp_path, "s6m2-pipeline-20200916-a1")
    for folder in kept_folders(work):
        assert (folder / PART).exists()
    assert work.diagnosis_queries_file("S01").exists()
    assert state.manifest_file("2020-09-16-a1").exists()


def test_a_state_outside_stage_6_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="names no pipeline state"):
        retention(SETTINGS, state_paths(tmp_path, "s5m2-kaggle"), T4, "job-7")
    other = {"name": "x2-pipeline", "mode": "full-customer", "milestone": "v2-s6-m2",
             "customers": "all", "releases": "served"}  # fmt: skip
    settings = parse_tick_settings({**SETTINGS.raw, "states": {**SETTINGS.raw["states"],
                                                                "other": other}})  # fmt: skip
    with pytest.raises(ValueError, match="not a stage-6 state"):
        retention(settings, state_paths(tmp_path, "x2-pipeline"), T4, "job-7")


def test_a_week_without_a_published_release_is_refused(tmp_path: Path) -> None:
    opened_t4(tmp_path)
    with pytest.raises(ValueError, match="no published or degraded release"):
        retention(SETTINGS, state_paths(tmp_path, PIPELINE), T4, "job-7")
    with pytest.raises(ValueError, match="no published or degraded release"):
        retention(SETTINGS, state_paths(tmp_path, PIPELINE), date(2020, 9, 9), "job-7")


def test_a_week_that_is_not_closed_is_refused(tmp_path: Path) -> None:
    plan, _ = opened_t4(tmp_path)
    publish_release(tmp_path, SETTINGS, PIPELINE, plan)
    state = pipeline_state(tmp_path, PIPELINE)
    with pytest.raises(ValueError, match="is not closed"):  # no K tick yet
        retention(SETTINGS, state_paths(tmp_path, PIPELINE), T4, "job-7")
    closing = decide(SETTINGS, PIPELINE, state, IDENTITY)
    finish_unit(state, closing, "c3-samples")
    with pytest.raises(ValueError, match="is not closed"):  # c2-evaluate has not finished
        retention(SETTINGS, state_paths(tmp_path, PIPELINE), T4, "job-7")
    finish_unit(state, closing, "c2-evaluate")
    supersede_attempt(SETTINGS, state, SupersedeRequest(K, 1, "a made-up reason"), IDENTITY)
    with pytest.raises(ValueError, match="is not closed"):  # its closing attempt was superseded
        retention(SETTINGS, state_paths(tmp_path, PIPELINE), T4, "job-7")


def test_the_smokes_rehearsal_week_is_listed(tmp_path: Path) -> None:
    # The smoke's releases are rehearsals; its plan lists its closed T4 week like the pipeline's.
    state, expected = closed_t4(tmp_path, SMOKE)
    assert pipeline_state(tmp_path, SMOKE).releases() == ["2020-09-16-a1"]
    with pytest.raises(ValueError, match="no published or degraded release"):
        week_release(state, T4)  # a served state's rule would refuse its only release
    assert week_release(state, T4, ("published", "degraded", "rehearsal")) == "2020-09-16-a1"
    plan = retention(SETTINGS, state_paths(tmp_path, SMOKE), T4, "job-7")
    assert {file.key: file.kind for file in plan.files} == expected
    assert plan.table.parent == state.results


def test_the_table_is_one_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bucket's mount uploads the whole object at every append: the table is written once."""
    from hmrec.tick_v2 import retention as module  # noqa: PLC0415

    closed_t4(tmp_path)
    plan = retention(SETTINGS, state_paths(tmp_path, PIPELINE), T4, "job-7")
    writes: list[int] = []

    def counted(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
        writes.append(len(rows))

    monkeypatch.setattr(module, "write_new_table", counted)
    record(plan.table, T4, plan.release, plan.files, LISTED)
    assert writes == [len(plan.files)] and len(plan.files) > 1
