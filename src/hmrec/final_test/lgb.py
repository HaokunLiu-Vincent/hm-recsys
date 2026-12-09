"""The LightGBM arm of stage 5: S2-f1 trained and scored for a target (v2-s5-m0; LightGBM side).

docs/proposal.md §5.14; configs/v2/rank.lock.yaml (lightgbm). For each target (the rehearsal's
V4, then T1-T4), S2-f1 (v1's locked hyperparameters on F0+F1, 40 negatives, data_random_seed and
seed 42) is trained on its window's samples as m1 trained it, to model.lightgbm.train_trees
(1,000) trees, by m1's code (hmrec.ranking.lgb_search: the locked entry, the parameters, the
Dataset, the training). The window's weeks are read where they are: an F or V week's wide table
and samples in stage 4's state, a T week's in m0's own. Then the target's panel is scored at the
lock's 600 trees without labels, as the lock's check scored it (hmrec.ranking.lgb_rescore's
reading of S2-f1), and the scores are kept: query_id, article_idx, score (float64).

The rehearsal (part r-lgb, V4): the model file's sha256 must be m1's of S2-f1 for V4, and the
scores must be lock-lgb's kept scores of V4, value for value, on every row whose inputs are
bit-equal to stage 4's wide table (hmrec.final_test.rehearsal.equal_input_rows).

A T target whose window holds a T week is recorded blind: no training rows or queries.

LightGBM side: this module never imports torch.
"""

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from hmrec.final_test import rehearsal
from hmrec.final_test.context import FinalTestRun, lgb_view, week_view
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    TIMING,
    TIMING_COLUMNS,
    blind_fields,
    check_row,
    folder_rows,
    write_rows,
)
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.context import RankingRun
from hmrec.ranking.lgb_rescore import arm_config
from hmrec.ranking.lgb_search import build_dataset, lgb_params, locked_entry, staged, train_timed
from hmrec.ranking.search_inputs import (
    Features,
    categorical_positions,
    features_of,
    index_of,
    read_target_part,
    target_parts,
    week_parts,
)
from hmrec.ranking.search_records import load_book
from hmrec.ranking.search_settings import RunConfig
from hmrec.union_search.parts import part_name

LOGGER = get_logger("final_test.lgb")
MODEL, SCORES = "lgb_model", "lgb_scores"
MODEL_FILE = "model.txt"
SCORE = "score"
S2F1 = "S2-f1"


def s2f1_config(run: FinalTestRun, trees: int) -> RunConfig:
    """S2-f1's recorded configuration (m1's records) read to `trees` trees."""
    book = load_book(run.state("lgb").state_root / "results")
    return arm_config(book.configs[S2F1], trees)


def check_against_lock(run: FinalTestRun, config: RunConfig, features: Features) -> None:
    """The trained configuration is the lock's LightGBM arm.

    Raises:
        ValueError: If the seed, the trees or the columns differ from the lock's.
    """
    arm = run.lock["lightgbm"]
    if config.seed != int(arm["seed"]) or run.settings.lightgbm_read_trees != int(arm["trees"]):
        raise ValueError(
            f"the LightGBM arm is the lock's seed {arm['seed']} at {arm['trees']} "
            f"trees, not {config.seed} at {run.settings.lightgbm_read_trees}"
        )
    if list(features.names) != list(arm["columns"]):
        raise ValueError("the LightGBM arm's columns are not the lock's")


def window_pairs(run: FinalTestRun, week: str) -> list[tuple[Path, Path]]:
    """A training week's (wide part, sample part) pairs, in the state that holds them."""
    return week_parts(replace(run.m0, paths=run.ranking_week_paths(week)), week)


def train(
    run: FinalTestRun, ranking: RankingRun, target: str
) -> tuple[lgb.Booster, dict[str, Any]]:
    """S2-f1 trained for the target on its window (see the module docstring)."""
    view = lgb_view(run, ranking)
    entry, config = locked_entry(view), s2f1_config(run, run.settings.lightgbm_train_trees)
    features = features_of(run.m0.columns, config, run.search)
    check_against_lock(run, config, features)
    window = run.settings.windows[target]
    started = time.perf_counter()
    index = index_of([(week, window_pairs(run, week)) for week in window], config.negatives)
    read = time.perf_counter() - started
    dataset_parameters, params = lgb_params(view, entry, config)
    setup = (categorical_positions(features, run.search.lightgbm.categorical), dataset_parameters,
             run.search.lightgbm.push_rows)  # fmt: skip
    started = time.perf_counter()
    dataset = build_dataset(index, features, setup)
    built = time.perf_counter() - started
    booster, ends = train_timed(params, dataset, config.max_trees)
    del dataset
    seconds = {"read": read, "dataset": built, "train": ends[-1]}
    return booster, {"window": list(window), "config": config.plain(), "seconds": seconds,
                     "features": list(features.names)}  # fmt: skip


def score(run: FinalTestRun, ranking: RankingRun, booster: lgb.Booster, staging: Path) -> float:
    """The target's panel scored at the lock's trees without labels, its parts kept; seconds."""
    config = s2f1_config(run, run.settings.lightgbm_read_trees)
    features = features_of(run.m0.columns, config, run.search)
    target = ranking.settings.v_weeks[0]
    started = time.perf_counter()
    for chunk, path in enumerate(target_parts(ranking, target)):
        keys, values = read_target_part(path, features)
        scores = np.zeros(0)
        for _, block, _ in staged(booster, values, config, run.base.num_threads):
            scores = block
        frame = keys.select(QUERY_ID, ARTICLE_IDX).with_columns(pl.Series(SCORE, scores))
        frame.write_parquet(staging / part_name(chunk))
    return time.perf_counter() - started


def blind_target(run: FinalTestRun, target: str) -> bool:
    """A target whose window holds a T week (its records are blind)."""
    return any(run.manifest.get(week).phase == "T" for week in run.settings.windows[target])


def commit_target(run: FinalTestRun, ranking: RankingRun, target: str) -> dict[str, Any]:
    """Train, keep the model, score and keep the scores (each committed once); the facts."""
    model_folder = run.paths.final_test_dir(MODEL, target)
    scores_folder = run.paths.final_test_dir(SCORES, target)
    staging = run.paths.final_test_staging_dir(run.run_id) / target
    facts: dict[str, Any] = {"target": target, "run_id": run.run_id}
    if not output_is_done(model_folder):
        booster, fields = train(run, ranking, target)
        (staging / MODEL).mkdir(parents=True, exist_ok=False)
        booster.save_model(str(staging / MODEL / MODEL_FILE))
        commit_folder(staging / MODEL, model_folder, {**fields, **facts})
    record = output_record(verified_folder(model_folder))
    if not output_is_done(scores_folder):
        booster = lgb.Booster(model_file=str(model_folder / MODEL_FILE))
        (staging / SCORES).mkdir(parents=True, exist_ok=False)
        seconds = score(run, ranking, booster, staging / SCORES)
        commit_folder(staging / SCORES, scores_folder, {
            **facts, "trees": run.settings.lightgbm_read_trees, "seconds": seconds,
            "model_sha256": record["files"][MODEL_FILE],
        })  # fmt: skip
    blind_fields(record, blind_target(run, target))
    return {"model": model_folder, "scores": scores_folder, "record": record}


def run_lgb_part(run: FinalTestRun, part: str) -> None:
    """One LightGBM part: r-lgb (V4, with the rehearsal's checks) or lgb-T1 ... lgb-T4."""
    files, checks, timing = [], [], []
    for week in run.settings.part(part).weeks:
        ranking, _ = week_view(run, week)
        started = time.perf_counter()
        out = commit_target(run, ranking, week)
        seconds = time.perf_counter() - started
        files += folder_rows(part, MODEL, week, out["model"], run.paths.state_root)
        files += folder_rows(part, SCORES, week, out["scores"], run.paths.state_root)
        if run.is_rehearsal_week(week):
            checks += rehearsal.check_lgb(run, part, (out["model"], out["scores"]))
        else:
            checks.append(check_row(part, week, "trained", "S2-f1 at 1,000 trees, read at 600"))
        timing.append({"part": part, "week": week, "step": "lgb", "seconds": repr(seconds),
                       "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
                       "machine_type": run.runtime.machine_type,
                       "num_threads": str(run.base.num_threads),
                       "git_commit": run.stamp.git_commit})  # fmt: skip
        LOGGER.info("%s: %s trained and scored in %.1f s", part, week, seconds)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
    write_rows(run.results, TIMING, part, TIMING_COLUMNS, timing)
