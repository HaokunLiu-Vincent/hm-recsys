"""hmrec.preranking.prerank_lock: the lock of v2's pre-ranker (v2-s3-m2; torch-free).

The committed folders are built in a temporary folder: the source run's tables in "m1", the
scoring's and the retraining's in "m2", and the retraining's records of the four weeks. The
sums are preranking_panel_fake's (Recall@300 0.3 to 0.3029 over the depths, 0.301 at 800 for
the retraining). Every timing row holds 360 timed seconds at 1 USD an hour: 0.1 USD a week.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from preranking_panel_fake import FINAL, SEARCH, SOURCE, WEEKS, final_rows, inputs, sums_rows

from hmrec.preranking.panel_plan import LockedModel, PanelStatus, resolve
from hmrec.preranking.prerank_lock import (
    LockContext,
    LockTables,
    load_prerank_lock,
    lock_document,
    write_lock,
)
from hmrec.preranking.search_records import (
    RUN_COLUMNS,
    RUNS,
    SEARCH_SUM_COLUMNS,
    SUMS,
    TIMING,
    TIMING_COLUMNS,
    table_file,
)
from hmrec.recall_diagnosis.records import write_new_table

RETRAIN = "m2-depth800-A"
COLUMNS = ("tt_dot", "seq_dot", "product_type_no")


def timing_rows(run: str) -> list[dict[str, str]]:
    """One row per week at 50 trees: 60 + 60 + 120 + 60 + 60 = 360 timed seconds."""
    seconds = {"read_seconds": "60", "prepare_seconds": "60", "train_seconds": "120",
               "table_read_seconds": "60", "score_seconds": "60"}  # fmt: skip
    return [{column: "1" for column in TIMING_COLUMNS} | seconds
            | {"run": run, "target": week, "point": "50", "usd_per_hour": "1.0"}
            for week in WEEKS]  # fmt: skip


def run_row(run: str) -> dict[str, str]:
    """The run's record row."""
    return {column: f"{column} of {run}" for column in RUN_COLUMNS} | {"run": run}


def committed(tmp_path: Path) -> tuple[LockTables, PanelStatus, dict]:
    """The folders, m2's status over them, and its runs' results."""
    tables = LockTables(tmp_path / "m1", tmp_path / "m2", tmp_path / "m2" / "records", tmp_path)
    rows = {FINAL: final_rows((0.300, 0.301, 0.302, 0.3029)),
            RETRAIN: sums_rows(RETRAIN, 800, 0.301)}  # fmt: skip
    for run, folder, sums in ((SOURCE, tables.m1, sums_rows(SOURCE, 1500, 0.3029)),
                              (FINAL, tables.m2, rows[FINAL]),
                              (RETRAIN, tables.m2, rows[RETRAIN])):  # fmt: skip
        folder.mkdir(parents=True, exist_ok=True)
        write_new_table(table_file(folder, SUMS, run), SEARCH_SUM_COLUMNS, sums)
        write_new_table(table_file(folder, TIMING, run), TIMING_COLUMNS, timing_rows(run))
        write_new_table(table_file(folder, RUNS, run), RUN_COLUMNS, [run_row(run)])
    (tables.records / RETRAIN).mkdir(parents=True)
    for week in WEEKS:
        record = {"run": RETRAIN, "target": week, "truncation": 1500,
                  "files": {"model.txt": f"sha-{week}"}}  # fmt: skip
        (tables.records / RETRAIN / f"{week}.json").write_text(json.dumps(record))
    plan = inputs(rows)
    return tables, resolve(plan), dict(plan.results)


def context(tmp_path: Path) -> tuple[LockContext, LockTables]:
    tables, status, results = committed(tmp_path)
    assert status.model == LockedModel(RETRAIN, 50, 800)
    config = replace(status.choice, depth=800)
    lock = LockContext(status, results, config, {"seed": 42}, SEARCH.targets,
                       (COLUMNS, ("product_type_no", "section_no"), "configs/columns.yaml", "c"),
                       (42, 160, 300, 0.8), (SOURCE, "2026-12-07", "docs/decisions.md, x"),
                       ("m2-panels", "states/s3m1-search"), "abc123")  # fmt: skip
    return lock, tables


def test_the_lock_names_the_choice_the_depth_the_model_and_the_values(tmp_path: Path) -> None:
    lock, tables = context(tmp_path)
    document = lock_document(lock, tables)
    assert document["depth"] == 800 and document["cut"] == 300
    assert document["choice"]["source"] == "added-A" and document["choice"]["trees"] == 50
    assert document["features"]["categorical"] == ["product_type_no"]
    model = document["model"]
    assert model["run"] == RETRAIN and model["files"]["F2"]["sha256"] == "sha-F2"
    assert model["files"]["F1"]["file"] == f"prerank_search/{RETRAIN}/F1/model.txt"
    measured = document["measured"]
    assert [entry["depth"] for entry in measured["scoring"]["depths"]] == [800, 1000, 1200, 1500]
    assert measured["at_locked_depth"]["recall"] == pytest.approx(0.301)
    assert measured["at_locked_depth"]["gates"] == "pass"
    assert measured["cost"]["usd_per_week"] == pytest.approx(0.1)
    assert sorted(document["source"]["runs"]) == sorted([SOURCE, FINAL, RETRAIN])
    assert len(document["source"]["tables"]) == 9 + len(WEEKS)


def test_the_lock_is_written_once_and_read_back(tmp_path: Path) -> None:
    lock, tables = context(tmp_path)
    path = tmp_path / "prerank.lock.yaml"
    assert load_prerank_lock(path) is None
    write_lock(path, lock_document(lock, tables))
    with pytest.raises(FileExistsError):
        write_lock(path, lock_document(lock, tables))
    read = load_prerank_lock(path)
    assert read is not None and read.model == LockedModel(RETRAIN, 50, 800)
    assert read.columns == COLUMNS and read.cut == 300 and read.panels_run == "m2-panels"
    assert read.model_sha256 == {week: f"sha-{week}" for week in WEEKS}


def test_no_lock_when_m2_stopped(tmp_path: Path) -> None:
    lock, tables = context(tmp_path)
    lock.status.stopped = "a gate fails"
    with pytest.raises(ValueError, match="no lock"):
        lock_document(lock, tables)
