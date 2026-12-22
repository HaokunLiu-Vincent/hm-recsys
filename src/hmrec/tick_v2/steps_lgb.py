"""The tick's steps on the LightGBM side (docs/mlops_v2.md §4.2).

o2-prerank, o3-lgb, and o5-shard's panel and scores. Each calls stage 5's function on the
tick's view; nothing is computed by new
code. Every output is committed once by stage 5's code, which skips an output that is committed.

    o2-prerank   the pre-ranker of the tick's week by the lock, on its window's samples
                 (hmrec.final_test.prerank.commit_model)
    o3-lgb       S2-f1 of the tick's week (1,000 trees), on its window's (wide, samples) pairs,
                 trained and committed WITHOUT scoring: the panel does not exist yet. The model
                 folder and its record are stage 5's (hmrec.final_test.lgb.train, commit_folder)
    panel        a shard's top-300 panel from the shard's table at depth 800, written without
                 labels (hmrec.final_test.prerank.commit_panel)
    lgb scores   a shard's panel scored at the lock's 600 trees (hmrec.final_test.lgb.
                 commit_target, which finds the model committed and only scores)
    full lgb     full-customer mode (v2-s6-m2): a shard is not the tick's week, so its panel is
                 scored by the tick's S2-f1 named here (stage 5's score, without labels), as
                 v2-s5-m2 scored a shard of K (hmrec.kaggle.shard_lgb, written again: the tick may
                 not import hmrec.kaggle)

In full-customer mode every function is given the shard's view (hmrec.tick_v2.view.shard_view).

This module loads lightgbm and never torch (AGENTS.md §5).
"""

from pathlib import Path

import lightgbm as lgb

from hmrec.final_test.context import FinalTestRun, week_view
from hmrec.final_test.lgb import MODEL, MODEL_FILE, SCORES, blind_target, score, train
from hmrec.final_test.lgb import commit_target as commit_lgb_target
from hmrec.final_test.prerank import commit_model, commit_panel
from hmrec.final_test.records import blind_fields, file_sha256
from hmrec.logging_utils import get_logger
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder
from hmrec.ranking.context import read_lock_document
from hmrec.ranking.steps import MODELS_RUN
from hmrec.tick_v2.monitoring import score_fields
from hmrec.tick_v2.view import TickView

LOGGER = get_logger("tick_v2.steps_lgb")


def prerank_model(view: TickView) -> Path:
    """o2-prerank: the pre-ranker of the tick's week, committed once; its folder."""
    ranking, _ = week_view(view, view.tick.week)
    return commit_model(view, ranking, view.tick.week)


def lgb_model(view: TickView) -> Path:
    """o3-lgb: S2-f1 of the tick's week, trained and committed once (no scores); its folder."""
    week = view.tick.week
    folder = view.paths.final_test_dir(MODEL, week)
    if output_is_done(folder):
        return verified_folder(folder)
    ranking, _ = week_view(view, week)
    booster: lgb.Booster
    booster, fields = train(view, ranking, week)
    staging = view.paths.final_test_staging_dir(view.run_id) / week / MODEL
    staging.mkdir(parents=True, exist_ok=False)
    booster.save_model(str(staging / MODEL_FILE))
    facts = {**fields, "target": week, "run_id": view.run_id}
    commit_folder(staging, folder, dict(blind_fields(facts, blind_target(view, week))))
    LOGGER.info("o3-lgb: S2-f1 of %s trained and committed", week)
    return verified_folder(folder)


def served_trees(view: TickView, task: str) -> int:
    """The trees the locks serve: the pre-ranker's (o2-prerank) or S2-f1's (o3-lgb)."""
    if task == "o3-lgb":
        return view.settings.lightgbm_read_trees
    return int(read_lock_document(view.m0)["configuration"]["num_trees"])


def shard_panel(view: TickView, shard: str) -> Path:
    """o5-shard's panel: the shard's top 300 by the tick's pre-ranker; its folder."""
    ranking, _ = week_view(view, shard)
    model = verified_folder(view.paths.prerank_search_dir(MODELS_RUN, view.tick.week))
    return commit_panel(view, ranking, shard, model)


def shard_lgb_scores(view: TickView, shard: str) -> Path:
    """o5-shard's LightGBM scores at 600 trees from o3's model; the scores' folder."""
    ranking, _ = week_view(view, shard)
    out = commit_lgb_target(view, ranking, shard)
    return Path(out["scores"])


def saved_model_scores(view: FinalTestRun, model: Path, week: str) -> Path:
    """A week's panel scored by a saved S2-f1 at the lock's trees, kept once; the scores' folder.

    The tick scores a shard with o3's model; v2-s6-m3's measurement on V4 (hmrec.kept_weeks) scores
    V4 with the record's: one code.

    Args:
        view: Stage 5's context (a shard's view for a shard); its state holds the week's wide table
            and gets the scores.
        model: The model file of a committed folder.
        week: The week, or the shard.
    """
    target = view.paths.final_test_dir(SCORES, week)
    if output_is_done(target):
        return verified_folder(target)
    ranking, _ = week_view(view, week)
    booster = lgb.Booster(model_file=str(model))
    staging = view.paths.final_test_staging_dir(view.run_id) / week / SCORES
    staging.mkdir(parents=True, exist_ok=False)
    seconds = score(view, ranking, booster, staging)
    commit_folder(
        staging,
        target,
        {
            "target": week,
            "trees": view.settings.lightgbm_read_trees,
            "seconds": seconds,
            "model_sha256": file_sha256(model),
            # The scores' sum and rows, for o8-publish's score mean (no shard's scores read again).
            **score_fields(staging),
            "run_id": view.run_id,
        },
    )
    LOGGER.info("%s: its panel scored by a saved S2-f1 in %.1f s", week, seconds)
    return verified_folder(target)


def full_lgb_scores(view: TickView, shard: str) -> Path:
    """Full-customer mode: the shard's panel scored by the tick's S2-f1 at the lock's trees.

    Committed once (skipped if committed); the scores' folder. `view` is the shard's view.
    """
    folder = view.paths.final_test_dir(SCORES, shard)
    if output_is_done(folder):
        return verified_folder(folder)
    model = verified_folder(view.paths.final_test_dir(MODEL, view.tick.week)) / MODEL_FILE
    return saved_model_scores(view, model, shard)
