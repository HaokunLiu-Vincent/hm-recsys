"""Tests for lgb600: S2-f1 scored again at its reading point (hmrec.ranking.lgb_rescore; v2-s4-m2).

LightGBM side (no torch). m1's state gets a small model of S2-f1 per target (69 columns of F0+F1,
four trees) and m1's tables of the run, whose sums at the reading points come from m1's staged
scoring and measure; the job must give the same sums exactly, and stop on a record that differs.
The labels are the fake's (monkeypatched); nothing reads a real label.
"""

from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from ranker_m1_fake import CONFIG, fake_m1
from ranking_dcn_fake import fake_dcn_run

from hmrec.csv_records import read_rows
from hmrec.r6_search.records import output_record
from hmrec.ranking import lgb_rescore
from hmrec.ranking.dcn_context import DcnRun
from hmrec.ranking.dcn_records import MODEL_COLUMNS, PART_COLUMNS, table_file
from hmrec.ranking.records import write_once
from hmrec.ranking.search_records import SUM_COLUMNS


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
