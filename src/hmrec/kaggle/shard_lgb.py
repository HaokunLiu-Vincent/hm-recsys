"""A shard's LightGBM-side steps: its panel and S2-f1's scores of it (v2-s5-m2; LightGBM).

docs/proposal.md §5.15. m0's code with the shard's models (hmrec.kaggle.context.ModelSet):

    panel       the pre-ranker's scores of the shard's table and the top 300 of each query,
                written WITHOUT labels by m0's commit_panel (hmrec.final_test.prerank)
    lgb_scores  the shard's panel scored by S2-f1 at the lock's 600 trees, without labels, by
                m0's score (hmrec.final_test.lgb), kept as final_test/lgb_scores/{shard}/

The models are K's for a K shard and m0's of T4 for a rehearsal shard (nothing trained again).
Each step runs in its own process and is skipped if its output is committed.

LightGBM side: this module never imports torch.
"""

import time

import lightgbm as lgb

from hmrec.final_test.context import week_view
from hmrec.final_test.lgb import MODEL_FILE, SCORES, score
from hmrec.final_test.prerank import commit_panel
from hmrec.final_test.records import file_sha256
from hmrec.kaggle.context import KaggleRun
from hmrec.logging_utils import get_logger
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder

LOGGER = get_logger("kaggle.shard_lgb")
PANEL_STEP, LGB_STEP = "panel", "lgb_scores"


def run_panel_step(run: KaggleRun, shard: str) -> None:
    """The shard's panel from its pre-ranker (committed once)."""
    view = run.shard_view(shard)
    ranking, _ = week_view(view, shard)
    folder = commit_panel(view, ranking, shard, verified_folder(run.models(shard).prerank))
    LOGGER.info("%s: the panel is in %s", shard, folder.relative_to(view.paths.state_root))


def run_lgb_step(run: KaggleRun, shard: str) -> None:
    """The shard's panel scored by its S2-f1 at the lock's trees (committed once)."""
    view = run.shard_view(shard)
    target = view.paths.final_test_dir(SCORES, shard)
    if output_is_done(target):
        LOGGER.info("%s: the LightGBM scores were committed before", shard)
        return
    model = verified_folder(run.models(shard).lgb) / MODEL_FILE
    ranking, _ = week_view(view, shard)
    booster = lgb.Booster(model_file=str(model))
    staging = view.paths.final_test_staging_dir(view.run_id) / shard / SCORES
    staging.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    seconds = score(view, ranking, booster, staging)
    commit_folder(
        staging,
        target,
        {
            "target": shard,
            "trees": view.settings.lightgbm_read_trees,
            "seconds": seconds,
            "model_sha256": file_sha256(model),
            "run_id": view.run_id,
        },
    )
    LOGGER.info("%s: scored in %.1f s", shard, time.perf_counter() - started)
