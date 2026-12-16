"""The LightGBM arm of v2-s5-m3: S2-f1 trained and scored per target and seed (LightGBM side).

docs/proposal.md §5.16; configs/v2/rank.lock.yaml (lightgbm). For each target and each of its
seeds (42, 43 and 44 on V1-V4; 42 on T1-T4), S2-f1 (v1's locked hyperparameters on F0+F1, 40
negatives, data_random_seed 42) is trained on its window's samples by stage 5's code
(hmrec.final_test.lgb: the window's (wide, samples) pairs, the locked entry, the parameters, the
Dataset), to the config's 1,000 trees, and the target's panel is scored at the lock's 600 trees
without labels; the scores are kept (query_id, article_idx, score float64). The window's weeks are
read where the view puts them: m3's own at 1,500, stage 4's at 800 for the control check.

A seed changes only LightGBM's `seed`, as v2-s4-m3 set seeds 43 and 44 (the user's point 5 of
2026-12-16): data_random_seed stays 42, so the Dataset is the same. Every other field of the
configuration is the lock's (check_arm).

The control check (c-lgb-V4, seed 42 on the frozen inputs at 800): the model file's sha256 is the
lock's model of V4 (m1's S2-f1).

LightGBM side: this module never imports torch.
"""

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import lightgbm as lgb

from hmrec.depth_followup.context import DepthRun, DepthView
from hmrec.depth_followup.records import (
    CHECKS,
    FILES,
    TIMING,
    lgb_model_kind,
    lgb_scores_kind,
)
from hmrec.final_test.context import lgb_view, week_view
from hmrec.final_test.lgb import MODEL_FILE, s2f1_config, score, window_pairs
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    FILE_COLUMNS,
    TIMING_COLUMNS,
    check_row,
    file_sha256,
    folder_rows,
    write_rows,
)
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.context import RankingRun
from hmrec.ranking.lgb_search import build_dataset, lgb_params, locked_entry, train_timed
from hmrec.ranking.search_inputs import Features, categorical_positions, features_of, index_of
from hmrec.ranking.search_settings import RunConfig

LOGGER = get_logger("depth_followup.lgb")


def check_arm(view: DepthView, config: RunConfig, features: Features, seed: int) -> None:
    """The configuration is the lock's LightGBM arm but for the seed, one of the config's.

    Raises:
        ValueError: If the seed is not one of the target's, or the trees or the columns are not
            the lock's.
    """
    arm = view.lock["lightgbm"]
    if config.seed != seed or view.settings.lightgbm_read_trees != int(arm["trees"]):
        raise ValueError(f"S2-f1 is read at the lock's {arm['trees']} trees with seed {seed}, not "
                         f"seed {config.seed} at {view.settings.lightgbm_read_trees}")  # fmt: skip
    if list(features.names) != list(arm["columns"]):
        raise ValueError("the LightGBM arm's columns are not the lock's")


def train(view: DepthView, ranking: RankingRun, target: str, seed: int) -> tuple[
    lgb.Booster, dict[str, Any]
]:  # fmt: skip
    """S2-f1 with one seed, trained for the target on its window (see the module docstring)."""
    search = lgb_view(view, ranking)
    entry = locked_entry(search)
    config = replace(s2f1_config(view, view.settings.lightgbm_train_trees), seed=seed)
    features = features_of(view.m0.columns, config, view.search)
    check_arm(view, config, features, seed)
    window = view.settings.windows[target]
    started = time.perf_counter()
    index = index_of([(week, window_pairs(view, week)) for week in window], config.negatives)
    read = time.perf_counter() - started
    dataset_parameters, params = lgb_params(search, entry, config)
    setup = (categorical_positions(features, view.search.lightgbm.categorical),
             dataset_parameters, view.search.lightgbm.push_rows)  # fmt: skip
    started = time.perf_counter()
    dataset = build_dataset(index, features, setup)
    built = time.perf_counter() - started
    booster, ends = train_timed(params, dataset, config.max_trees)
    del dataset
    seconds = {"read": read, "dataset": built, "train": ends[-1]}
    return booster, {"window": list(window), "seed": seed, "config": config.plain(),
                     "seconds": seconds, "features": list(features.names)}  # fmt: skip


def commit_target(view: DepthView, ranking: RankingRun, target: str, seed: int) -> dict[
    str, Path
]:  # fmt: skip
    """Train, keep the model, score and keep the scores (each committed once); the folders."""
    model_folder = view.paths.final_test_dir(lgb_model_kind(seed), target)
    scores_folder = view.paths.final_test_dir(lgb_scores_kind(seed), target)
    staging = view.paths.final_test_staging_dir(view.run_id) / f"{target}-seed{seed}"
    facts: dict[str, Any] = {"target": target, "seed": seed, "depth": view.depth,
                             "run_id": view.run_id}  # fmt: skip
    if not output_is_done(model_folder):
        booster, fields = train(view, ranking, target, seed)
        (staging / "model").mkdir(parents=True, exist_ok=False)
        booster.save_model(str(staging / "model" / MODEL_FILE))
        commit_folder(staging / "model", model_folder, {**fields, **facts})
    record = output_record(verified_folder(model_folder))
    if not output_is_done(scores_folder):
        booster = lgb.Booster(model_file=str(model_folder / MODEL_FILE))
        (staging / "scores").mkdir(parents=True, exist_ok=False)
        seconds = score(view, ranking, booster, staging / "scores")
        commit_folder(staging / "scores", scores_folder, {
            **facts, "trees": view.settings.lightgbm_read_trees, "seconds": seconds,
            "model_sha256": record["files"][MODEL_FILE],
        })  # fmt: skip
    return {"model": verified_folder(model_folder), "scores": verified_folder(scores_folder)}


def control_check(view: DepthView, part: str, week: str, model: Path) -> dict[str, str]:
    """c-lgb-V4: the model's sha256 is the lock's model of the week (m1's S2-f1).

    Raises:
        ValueError: Otherwise.
    """
    expected = str(view.lock["lightgbm"]["models"][week]["sha256"])
    found = file_sha256(model / MODEL_FILE)
    if found != expected:
        raise ValueError(f"the control S2-f1 of {week} has sha256 {found}, the lock's {expected}")
    return check_row(part, week, "lgb_model", f"sha256 {found} = the lock's (m1's S2-f1)")


def run_lgb_part(run: DepthRun, part: str) -> None:
    """One LightGBM part: c-lgb-V4 (seed 42), lgb-V1 ... lgb-V4 (three seeds), lgb-T1 ... lgb-T4."""
    view = run.view(part)
    files, checks, timing = [], [], []
    for week in run.settings.part(part).weeks:
        ranking, _ = week_view(view, week)
        seeds = (42,) if view.control else run.settings.seeds_of(week)
        for seed in seeds:
            started = time.perf_counter()
            out = commit_target(view, ranking, week, seed)
            seconds = time.perf_counter() - started
            files += folder_rows(part, lgb_model_kind(seed), week, out["model"],
                                 run.paths.state_root)  # fmt: skip
            files += folder_rows(part, lgb_scores_kind(seed), week, out["scores"],
                                 run.paths.state_root)  # fmt: skip
            if view.control:
                checks.append(control_check(view, part, week, out["model"]))
            else:
                checks.append(check_row(part, week, f"seed {seed}",
                                        "S2-f1 at 1,000 trees, read at 600"))  # fmt: skip
            timing.append({"part": part, "week": week, "step": f"lgb-seed{seed}",
                           "seconds": repr(seconds), "process_max_rss_gb":
                               repr(read_process_peak_memory().process_max_rss_gb),
                           "machine_type": view.runtime.machine_type,
                           "num_threads": str(view.base.num_threads),
                           "git_commit": view.stamp.git_commit})  # fmt: skip
            LOGGER.info("%s: %s seed %d trained and scored in %.1f s", part, week, seed, seconds)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
    write_rows(run.results, TIMING, part, TIMING_COLUMNS, timing)
