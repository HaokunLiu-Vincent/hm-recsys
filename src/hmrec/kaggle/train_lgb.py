"""K's LightGBM models: the pre-ranker and S2-f1, trained once (v2-s5-m2; LightGBM side).

docs/proposal.md §5.15. As every week before it, K is trained on the four weeks before it,
T1-T4, by the locks' settings; nothing is tuned:

    prerank-K   the lock's pre-ranker (configs/v2/prerank.lock.yaml) by m0's commit_model
                (hmrec.final_test.prerank): the samples of T1-T3 are read in m0's state, T4's in
                m2's own (hmrec.kaggle.context.KaggleView.prerank_samples_paths)
    lgb-K       S2-f1 as m0 trained it (1,000 trees, read at the lock's 600; seed 42; m0's
                checks against the lock): its training rows are each week's (wide part, sample
                part) pairs, where T4's wide table is m0's and T4's samples are m2's (pairs_of)

The models go to prerank_search/m0-models/K/ and final_test/lgb_model/K/ of m2's state. K's
training rows are counted in the record (T4's labels are training labels now; m0's blind rule
was for the T weeks before their evaluation).

LightGBM side: this module never imports torch.
"""

import time
from pathlib import Path
from typing import Any

import lightgbm as lgb

from hmrec.final_test.context import lgb_view, week_view
from hmrec.final_test.lgb import MODEL, MODEL_FILE, check_against_lock, s2f1_config
from hmrec.final_test.prerank import commit_model
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    check_row,
    folder_rows,
    write_rows,
)
from hmrec.kaggle.context import TEST, KaggleRun, KaggleView
from hmrec.logging_utils import get_logger
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder
from hmrec.ranking.context import RankingRun
from hmrec.ranking.lgb_search import build_dataset, lgb_params, locked_entry, train_timed
from hmrec.ranking.search_inputs import categorical_positions, features_of, index_of
from hmrec.union_search.parts import part_files

LOGGER = get_logger("kaggle.train_lgb")
WIDE, SAMPLES = "wide", "samples"


def pairs_of(view: KaggleView, week: str) -> list[tuple[Path, Path]]:
    """A training week's (wide part, sample part) pairs.

    The wide table is m0's; the samples are m0's (T1-T3) or m2's (T4).

    Raises:
        ValueError: If the two folders hold another number of parts.
    """
    wide = part_files(verified_folder(view.state(TEST).ranking_output_dir(week, WIDE)))
    root = view.paths if view.own_training_week(week) else view.state(TEST)
    samples = part_files(verified_folder(root.ranking_output_dir(week, SAMPLES)))
    if len(wide) != len(samples):
        raise ValueError(f"{week}: {len(wide)} wide parts against {len(samples)} sample parts")
    return list(zip(wide, samples, strict=True))


def train_s2f1(view: KaggleView, ranking: RankingRun) -> tuple[lgb.Booster, dict[str, Any]]:
    """S2-f1 trained for K on T1-T4 (m0's training, with pairs_of)."""
    search = lgb_view(view, ranking)
    entry, config = locked_entry(search), s2f1_config(view, view.settings.lightgbm_train_trees)
    features = features_of(view.m0.columns, config, view.search)
    check_against_lock(view, config, features)
    window = view.window
    started = time.perf_counter()
    index = index_of([(week, pairs_of(view, week)) for week in window], config.negatives)
    read = time.perf_counter() - started
    dataset_parameters, params = lgb_params(search, entry, config)
    setup = (
        categorical_positions(features, view.search.lightgbm.categorical),
        dataset_parameters,
        view.search.lightgbm.push_rows,
    )
    started = time.perf_counter()
    dataset = build_dataset(index, features, setup)
    built = time.perf_counter() - started
    rows = int(sum(part.rows for part in index.parts))
    positives = int(index.labels.sum())
    booster, ends = train_timed(params, dataset, config.max_trees)
    del dataset
    return booster, {
        "window": list(window),
        "config": config.plain(),
        "seconds": {"read": read, "dataset": built, "train": ends[-1]},
        "features": list(features.names),
        "rows": rows,
        "positives": positives,
        "trees": len(ends),
    }


def run_prerank_k(run: KaggleRun, part: str) -> None:
    """prerank-K: the lock's pre-ranker of K (m0's commit_model, committed once)."""
    view = run.k_view()
    ranking, _ = week_view(view, run.settings.week.name)
    folder = commit_model(view, ranking, run.settings.week.name)
    write_rows(
        run.results,
        FILES,
        part,
        FILE_COLUMNS,
        folder_rows(part, "prerank_model", run.settings.week.name, folder, view.paths.state_root),
    )
    write_rows(
        run.results,
        CHECKS,
        part,
        CHECK_COLUMNS,
        [
            check_row(
                part, run.settings.week.name, "prerank_model", "the lock's pre-ranker on T1-T4"
            )
        ],
    )


def run_lgb_k(run: KaggleRun, part: str) -> None:
    """lgb-K: S2-f1 of K trained on T1-T4 and kept (committed once)."""
    view = run.k_view()
    k = run.settings.week.name
    folder = view.paths.final_test_dir(MODEL, k)
    if not output_is_done(folder):
        ranking, _ = week_view(view, k)
        booster, fields = train_s2f1(view, ranking)
        staging = view.paths.final_test_staging_dir(view.run_id) / k / MODEL
        staging.mkdir(parents=True, exist_ok=False)
        booster.save_model(str(staging / MODEL_FILE))
        commit_folder(staging, folder, {**fields, "target": k, "run_id": view.run_id})
        LOGGER.info(
            "%s: S2-f1 trained on %d rows (%d positives), %d trees",
            part,
            fields["rows"],
            fields["positives"],
            fields["trees"],
        )
    folder = verified_folder(folder)
    write_rows(
        run.results,
        FILES,
        part,
        FILE_COLUMNS,
        folder_rows(part, MODEL, k, folder, view.paths.state_root),
    )
    write_rows(
        run.results,
        CHECKS,
        part,
        CHECK_COLUMNS,
        [check_row(part, k, "trained", "S2-f1 at 1,000 trees on T1-T4, read at 600")],
    )
