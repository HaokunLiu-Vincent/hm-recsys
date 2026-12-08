"""Tests for hmrec.ranking.lgb_search (v2-s4-m1, LightGBM side).

On tiny random data: a seed changes the bagging and feature-sampling draws but not the bins of
the shared Dataset; a longer training has the same first trees (what the extension's check
relies on). On the tiny fake m0 state (ranking_search_fake): S0's four parts (with the reader
check in S0-V1), an extension of the reference whose sums equal the first run's, and the final
job. The labels and v1's locked entry are stand-ins (monkeypatched); nothing reads a real label.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from ranking_search_fake import build_fake_m0, fake_search_run

from hmrec.csv_records import read_rows
from hmrec.paths import get_paths
from hmrec.ranker.runtime import LightGBMRuntime
from hmrec.ranker.train import first_trees_sha256
from hmrec.ranker.v2_entry import V2LockedRanker, locked_for_v2
from hmrec.ranking import lgb_search
from hmrec.ranking.lgb_search import (
    COMPARISON_COLUMNS,
    IMPORTANCE_COLUMNS,
    READER_CHECK_COLUMNS,
    lgb_params,
    run_final,
    run_part,
    train_timed,
)
from hmrec.ranking.search_context import SearchRun, search_status
from hmrec.ranking.search_plan import DECISION_COLUMNS, JobPart, RunSpec, SearchStatus
from hmrec.ranking.search_records import (
    CHECK_COLUMNS,
    PART_COLUMNS,
    SUM_COLUMNS,
    load_book,
    table_file,
)
from hmrec.v2_runtime import V2Runtime

PROJECT = get_paths()


def fake_entry() -> V2LockedRanker:
    runtime = cast(V2Runtime, SimpleNamespace(num_threads=2))
    return locked_for_v2(PROJECT, LightGBMRuntime("4.7.0", "test", "test"), runtime)


def tiny_dataset(params: dict[str, Any]) -> lgb.Dataset:
    rng = np.random.default_rng(3)
    values = rng.normal(size=(400, 6)).astype(np.float32)
    labels = (values[:, 0] + rng.normal(size=400) > 1.0).astype(np.float32)
    dataset = lgb.Dataset(values, label=labels, group=[20] * 20, params=params,
                          free_raw_data=False)  # fmt: skip
    return dataset.construct()


def test_a_seed_changes_the_draws_not_the_bins(tmp_path: Path) -> None:
    run = fake_search_run(tmp_path)
    entry = fake_entry()
    config = replace(run.settings.lightgbm.reference, min_data_in_leaf=5, num_leaves=7)
    dataset_parameters, params42 = lgb_params(run, entry, config)
    _, params43 = lgb_params(run, entry, replace(config, seed=43))
    assert params43["data_random_seed"] == params42["data_random_seed"] == 42
    assert params42["objective"] == "lambdarank" and params42["bagging_fraction"] == 0.8
    dataset = tiny_dataset(dataset_parameters)
    first, _ = train_timed(params42, dataset, 6)
    again, _ = train_timed(params42, dataset, 6)
    other, _ = train_timed(params43, dataset, 6)
    assert first.model_to_string() == again.model_to_string()
    assert first_trees_sha256(first, 6) != first_trees_sha256(other, 6)


def test_a_longer_training_has_the_same_first_trees(tmp_path: Path) -> None:
    run = fake_search_run(tmp_path)
    config = replace(run.settings.lightgbm.reference, min_data_in_leaf=5, num_leaves=7)
    dataset_parameters, params = lgb_params(run, fake_entry(), config)
    dataset = tiny_dataset(dataset_parameters)
    short, ends = train_timed(params, dataset, 4)
    longer, _ = train_timed(params, dataset, 6)
    assert len(ends) == 4
    assert first_trees_sha256(short, 4) == first_trees_sha256(longer, 4)


def patched(run: SearchRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answers = build_fake_m0(run, tmp_path)
    monkeypatch.setattr(lgb_search, "target_answers", lambda job, part, target: answers[target])
    monkeypatch.setattr(lgb_search, "locked_entry", lambda job: fake_entry())


def run_s0(run: SearchRun) -> None:
    status = search_status(run)
    for part in list(status.runnable):
        run_part(run, part)


def test_s0_its_extension_and_the_final_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = fake_search_run(tmp_path)
    patched(run, tmp_path, monkeypatch)
    run_s0(run)
    results = run.results
    check = read_rows(table_file(results, "reader_check", "S0-V1"), READER_CHECK_COLUMNS)
    assert check[0]["equal"] == "True"
    book = load_book(results)
    assert book.parts == {"S0-V1", "S0-V2", "S0-V3", "S0-V4"}
    assert book.has_run("S0-seed43", tuple(run.settings.targets))
    checks = read_rows(table_file(results, "search_checks", "S0-V2"), CHECK_COLUMNS)
    assert {row["check"] for row in checks} == {"prerank"}
    status = search_status(run)
    assert status.spread is not None and status.reference is not None
    # The extension of the reference: its first points equal the first run's sums.
    reference = run.settings.lightgbm.reference
    extension = RunSpec("S0-seed42-x", "S0", run.settings.extension(reference),
                        extends="S0-seed42")  # fmt: skip
    run_part(run, JobPart(extension.name, (extension,), tuple(run.settings.targets)))
    extended = read_rows(table_file(results, "search_checks", extension.name), CHECK_COLUMNS)
    assert {row["check"] for row in extended} == {"prerank", "extension"}
    rows = read_rows(table_file(results, "search_sums", extension.name), SUM_COLUMNS)
    assert {int(row["point"]) for row in rows} == {2, 4, 6}
    # The final job with the reference as the final incumbent (the walk's last reading).
    final = SearchStatus(reference=status.reference, final=status.reference,
                         reports=status.reports)  # fmt: skip
    run_final(run, final)
    scores = pl.read_parquet(
        run.paths.ranking_search_dir("final-reference", "V3") / "part-00000.parquet"
    )
    assert scores.columns == ["query_id", "article_idx", "score"]
    assert scores["score"].dtype == pl.Float64
    importance = read_rows(table_file(results, "final_importance", "final"), IMPORTANCE_COLUMNS)
    assert {row["group"] for row in importance} <= {"F0-A", "F0-B", "F0-C", "F0-D", "F0-E"}
    comparison = read_rows(table_file(results, "final_comparison", "final"), COMPARISON_COLUMNS)
    assert [row["week"] for row in comparison][:5] == ["V1", "V2", "V3", "V4", "V1+V2+V3+V4"]
    assert all(float(row["final_minus_reference"]) == 0.0 for row in comparison)
    decisions = read_rows(table_file(results, "search_decisions", "final"), DECISION_COLUMNS)
    assert [row["outcome"] for row in decisions] == ["seed", "seed"]
    assert read_rows(table_file(results, "search_parts", "final"), PART_COLUMNS)


def test_a_part_that_is_not_runnable_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = fake_search_run(tmp_path)
    patched(run, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="not runnable"):
        lgb_search.run_search_part(run, "S1-lr0p1")
