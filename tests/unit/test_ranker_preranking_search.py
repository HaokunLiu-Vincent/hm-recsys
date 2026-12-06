"""hmrec.preranking.lgb_search and lgb_check: the LightGBM runs of v2-s3-m1 (LightGBM side).

- The Dataset built from the samples' files one at a time equals, byte for byte, the Dataset of
  one array read by m0's reader, with the config's data_random_seed; without it LightGBM samples
  the bins of the two differently (lightgbm.Dataset.get_params drops `seed`).
- The raw score at k trees, summed block by block, is the model's raw score at k trees.
- A run on the small state (preranking_search_fake): its tables, its R6 check, its models; a
  committed target is not trained again; the final scoring gives the run's own sums.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pytest
from preranking_search_fake import NAMES, WEEKS, fake_search_run

from hmrec.preranking import lgb_search
from hmrec.preranking.lgb_check import (
    incumbent_config,
    reader_check,
    run_lgb_mode_timing,
    run_lgb_read_timing,
    run_lgb_timing,
)
from hmrec.preranking.lgb_search import (
    block_scores,
    build_dataset,
    lgb_params,
    run_final_lgb,
    run_lgb,
)
from hmrec.preranking.search_context import SearchRun
from hmrec.preranking.search_job import local_copies, training_index
from hmrec.preranking.search_plan import FinalConfig, LgbConfig, RunSpec
from hmrec.preranking.search_records import load_finished
from hmrec.preranking.training_rows import read_training_rows

CONFIG = LgbConfig("binary", 0.1, 20, 5, 7, 5, 160, ("base",), 1500)


def binary(dataset: lgb.Dataset, path: Path) -> bytes:
    dataset.save_binary(str(path))
    return path.read_bytes()


def array_dataset(run: SearchRun, params: dict[str, Any]) -> lgb.Dataset:
    """m0's way: one array read by m0's reader."""
    rows = read_training_rows(run.prerank, WEEKS, NAMES, CONFIG.negatives)
    dataset = lgb.Dataset(rows.values, label=rows.labels.astype(np.float32),
                          feature_name=list(NAMES), categorical_feature=[2, 3, 4],
                          params=params, free_raw_data=True)  # fmt: skip
    return dataset.construct()


def test_the_dataset_from_files_equals_one_arrays(tmp_path: Path) -> None:
    run, _ = fake_search_run(tmp_path)
    params = lgb_params(run, CONFIG, 0) | {"bin_construct_sample_cnt": 50}
    with local_copies() as copies:
        index = training_index(run, "F1", (CONFIG.negatives, CONFIG.depth), copies)
        from_files = build_dataset(run, index, NAMES, params)
        datasets = (build_dataset(run, index, NAMES, params), array_dataset(run, params))
        seedless = {key: value for key, value in params.items() if key != "data_random_seed"}
        unseeded = build_dataset(run, index, NAMES, seedless)
    assert binary(from_files, tmp_path / "a.bin") == binary(array_dataset(run, params),
                                                            tmp_path / "b.bin")  # fmt: skip
    trained = [lgb.train(params, dataset, 10).model_to_string() for dataset in datasets]
    assert trained[0] == trained[1]
    # Without data_random_seed, the two ways sample the bins differently.
    assert binary(unseeded, tmp_path / "c.bin") != binary(
        array_dataset(run, seedless), tmp_path / "d.bin")  # fmt: skip


def test_scores_summed_by_blocks_are_the_models_scores(tmp_path: Path) -> None:
    run, _ = fake_search_run(tmp_path)
    params = lgb_params(run, CONFIG, 0)
    with local_copies() as copies:
        index = training_index(run, "F1", (160, 1500), copies)
        booster = lgb.train(params, build_dataset(run, index, NAMES, params), 20)
    values = np.random.default_rng(0).normal(size=(200, len(NAMES))).astype(np.float32)
    scores, seconds = block_scores(booster, values, [5, 10, 20], 2)
    assert len(seconds) == 3
    first = np.asarray(booster.predict(values, num_iteration=5, raw_score=True), np.float64)
    assert np.array_equal(scores[0], first.astype(np.float32))
    for point, score in zip([10, 20], scores[1:], strict=True):
        whole = np.asarray(booster.predict(values, num_iteration=point, raw_score=True))
        assert np.allclose(score, whole, rtol=1e-6, atol=1e-6)


def test_lambdarank_gets_its_truncation_and_norm(tmp_path: Path) -> None:
    run, _ = fake_search_run(tmp_path)
    binary_params = lgb_params(run, CONFIG, 80)
    ranking = lgb_params(run, replace(CONFIG, objective="lambdarank"), 80)
    assert "lambdarank_truncation_level" not in binary_params
    assert ranking["lambdarank_truncation_level"] == 80 and ranking["lambdarank_norm"] is True
    assert ranking["data_random_seed"] == 42 and ranking["deterministic"] is True


def test_a_run_and_its_final_scoring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, labels = fake_search_run(tmp_path)
    monkeypatch.setattr(lgb_search, "answers_labels", lambda *_: labels)
    spec = RunSpec("L1-test", "L1", CONFIG)
    run_lgb(run, spec)
    results = run.paths.state_root / "results"
    values, done = load_finished(results, ["F1"])
    assert done == {"L1-test"}
    curve = values["L1-test"].curve(1500, 300)
    assert [point for point, _ in curve] == [5, 10, 15, 20]
    assert all(0 < value.pooled <= 1 for _, value in curve)
    record = (results / "search_timing_L1-test.csv").read_text()
    assert record.count("\n") == 1 + 4  # one row per reading point
    with pytest.raises(FileExistsError):
        run_lgb(run, spec)  # the targets are committed; the tables are written once
    final = RunSpec("final-lightgbm", "final", FinalConfig("lightgbm", "L1-test", 15))
    run_final_lgb(run, final, spec)
    values, _ = load_finished(results, ["F1"])
    assert values["final-lightgbm"].at(15, 1500, 300) == replace(
        values["L1-test"].at(15, 1500, 300), name="final-lightgbm@15")  # fmt: skip
    assert {(d, k) for (_, d, k) in values["final-lightgbm"].values} == {
        (d, k) for d in (800, 1000, 1200, 1500) for k in (100, 200, 300, 500)}  # fmt: skip
    scores = run.paths.prerank_search_dir("final-lightgbm", "F1")
    assert sum(1 for _ in scores.glob("part-*.parquet")) == 2


def test_the_reader_check_holds_on_the_small_state(tmp_path: Path) -> None:
    run, _ = fake_search_run(tmp_path)
    folder = tmp_path / "bins"
    folder.mkdir()
    row = reader_check(run, replace(incumbent_config(run), negatives=40), [], folder)
    assert row["equal"] == "True" and row["m0_sha256"] == row["parts_sha256"]


def test_the_time_only_run_on_the_small_state(tmp_path: Path) -> None:
    run, _ = fake_search_run(tmp_path)
    timing = run_lgb_timing(run)
    assert timing["check"]["equal"] == "True"
    names = [row["variant"] for row in timing["variants"]]
    assert names == [variant.name for variant in run.settings.timing.variants]
    assert int(timing["scoring"]["trees"]) == run.settings.timing.trees
    assert timing["scoring"]["block"] == str(run.settings.timing.predict_block)
    results = run.paths.state_root / "results"
    for table in ("reader_check", "timing_variants", "timing_scoring", "timing_memory"):
        assert (results / f"{table}_lightgbm.csv").exists(), table
    with pytest.raises(ValueError, match="has run already"):
        run_lgb_timing(run)


def test_the_reading_and_fixed_variants_run_on_the_small_state(tmp_path: Path) -> None:
    run, _ = fake_search_run(tmp_path)
    timing = run_lgb_read_timing(run)
    assert [row["variant"] for row in timing["variants"]] == ["not_deterministic"]
    assert (run.paths.state_root / "results" / "timing_read_c4-highcpu-16.csv").exists()
    with pytest.raises(ValueError, match="has run already"):
        run_lgb_read_timing(run)


def test_the_mode_run_on_the_small_state(tmp_path: Path) -> None:
    run, _ = fake_search_run(tmp_path)
    timing = run_lgb_mode_timing(run)
    assert [row["mode"] for row in timing["modes"]] == ["row_wise", "col_wise", "neither"]
    assert timing["fastest"] in ("row_wise", "col_wise")
    assert [row["block"] for row in timing["blocks"]] == ["25", "50", "100"]
    assert [row["calls"] for row in timing["blocks"]] == ["4", "2", "1"]
    with pytest.raises(ValueError, match="has run already"):
        run_lgb_mode_timing(run)
