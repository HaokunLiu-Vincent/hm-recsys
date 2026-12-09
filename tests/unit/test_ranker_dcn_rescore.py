"""Tests for lgb600: S2-f1 scored again at its reading point (hmrec.ranking.lgb_rescore; v2-s4-m2).

LightGBM side (no torch). m1's state gets a small model of S2-f1 per target (69 columns of F0+F1,
four trees) and m1's tables of the run, whose sums at the reading points come from m1's staged
scoring and measure; the job must give the same sums exactly, and stop on a record that differs.
The labels are the fake's (monkeypatched); nothing reads a real label.
"""

import json
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from ranking_dcn_fake import fake_dcn_run

from hmrec.csv_records import read_rows
from hmrec.preranking.answers import WeekAnswers
from hmrec.r6_search.records import commit_folder, output_record
from hmrec.ranking import lgb_rescore
from hmrec.ranking.dcn_context import DcnRun
from hmrec.ranking.dcn_records import MODEL_COLUMNS, PART_COLUMNS, table_file
from hmrec.ranking.lgb_search import MODEL_FILE, staged
from hmrec.ranking.records import write_once
from hmrec.ranking.search_inputs import Features, read_target_part, target_parts
from hmrec.ranking.search_measure import (
    Sums,
    add_sums,
    order_by_score,
    part_labels,
    point_sums,
    week_labels,
)
from hmrec.ranking.search_records import PART_COLUMNS as M1_PART_COLUMNS
from hmrec.ranking.search_records import SUM_COLUMNS, TIMING_COLUMNS, sum_rows
from hmrec.ranking.search_settings import RunConfig

TARGETS = ("V1", "V2", "V3", "V4")
CONFIG = RunConfig(learning_rate=0.05, max_trees=4, read_every=2, num_leaves=4,
                   min_data_in_leaf=5, negatives=40, groups=("f0", "f1"), zscore=False,
                   seed=42)  # fmt: skip


def fake_m1(run: DcnRun, answers: dict[str, WeekAnswers], tmp_path: Path) -> None:
    """S2-f1's models of V1-V4 in m1's state, and m1's tables of the run (sums at 2 and 4)."""
    features = Features(run.m0.columns.of_groups(CONFIG.groups), (), "")
    rng = np.random.default_rng(3)
    rows = []
    for target in TARGETS:
        values = rng.normal(size=(200, len(features.names)))
        data = lgb.Dataset(values, label=rng.integers(0, 2, 200), params={"verbose": -1})
        booster = lgb.train({"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 5,
                             "verbose": -1, "num_threads": 1}, data, num_boost_round=4)  # fmt: skip
        staged_folder = tmp_path / "m1" / target
        staged_folder.mkdir(parents=True)
        booster.save_model(str(staged_folder / MODEL_FILE))
        commit_folder(staged_folder, run.m1_paths.ranking_search_dir("S2-f1", target), {})
        labels = week_labels(answers[target], target, run.slices)
        sums: Sums = {}
        for path in target_parts(run.m0, target):
            keys, part = read_target_part(path, features)
            for point, scores, _ in staged(booster, part, CONFIG, 1):
                add_sums(sums, point, order_by_score(keys, scores, 12), part_labels(labels, keys),
                         12)  # fmt: skip
        rows += sum_rows("S2-f1", target, point_sums(sums))
    write_once(table_file(run.m1_results, "search_sums", "S2-f1"), SUM_COLUMNS, rows)
    write_once(table_file(run.m1_results, "search_timing", "S2-f1"), TIMING_COLUMNS, [])
    part = dict.fromkeys(M1_PART_COLUMNS, "x") | {
        "part": "S2-f1",
        "configs": json.dumps({"S2-f1": CONFIG.plain()}),
    }
    write_once(table_file(run.m1_results, "search_parts", "S2-f1"), M1_PART_COLUMNS, [part])


def ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DcnRun:
    """The fake run with m1's S2-f1, the unit parts finished, the arm read at 4 trees."""
    run, answers = fake_dcn_run(tmp_path)
    monkeypatch.setattr(lgb_rescore, "target_answers", lambda job, part, target: answers[target])
    fake_m1(run, answers, tmp_path)
    for name in ("unit-gpu", "unit-cpu"):
        write_once(table_file(run.results, "dcn_parts", name), PART_COLUMNS,
                   [dict.fromkeys(PART_COLUMNS, "x") | {"part": name}])  # fmt: skip
    arm = replace(run.settings.lightgbm_arm, trees=4, rule_trees=2)
    return replace(run, settings=replace(run.settings, lightgbm_arm=arm))


def test_lgb600_equals_m1s_record_and_keeps_the_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ready(tmp_path, monkeypatch)
    lgb_rescore.run_lgb600(run)
    mine = read_rows(table_file(run.results, "dcn_sums", "lgb600"), SUM_COLUMNS)
    m1 = read_rows(table_file(run.m1_results, "search_sums", "S2-f1"), SUM_COLUMNS)
    expected = [{**row, "run": "S2-f1-4"} for row in m1 if row["point"] == "4"]
    assert mine == expected
    record = output_record(run.paths.ranking_dcn_dir("S2-f1-4", "V2"))
    assert [row["check"] for row in record["checks"]] == ["m1_record", "prerank"]
    # The model is named by its place in the bucket, never by the mount's absolute path.
    assert record["model"] == "states/s4m1-lgb/ranking_search/S2-f1/V2/model.txt"
    kept = pl.read_parquet(run.paths.ranking_dcn_dir("S2-f1-4", "V2") / "part-00000.parquet")
    assert kept.columns == ["query_id", "article_idx", "score"]
    assert kept["score"].dtype == pl.Float64 and kept.height == 18
    models = read_rows(table_file(run.results, "dcn_models", "lgb600"), MODEL_COLUMNS)
    assert len(models) == 8  # two parts a target


def test_lgb600_stops_on_a_record_that_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ready(tmp_path, monkeypatch)
    path = table_file(run.m1_results, "search_sums", "S2-f1")
    rows = read_rows(path, SUM_COLUMNS)
    rows[-1] = {**rows[-1], "ap_sum": repr(float(rows[-1]["ap_sum"]) + 1e-12)}
    path.unlink()
    write_once(path, SUM_COLUMNS, rows)
    with pytest.raises(ValueError, match="m1's record"):
        lgb_rescore.run_lgb600(run)


def test_the_reading_point_must_be_one_of_the_runs() -> None:
    with pytest.raises(ValueError, match="reading point"):
        lgb_rescore.arm_config(CONFIG.plain(), 3)
    with pytest.raises(ValueError, match="reading point"):
        lgb_rescore.arm_config(CONFIG.plain(), 6)
    assert lgb_rescore.arm_config(CONFIG.plain(), 2).max_trees == 2
