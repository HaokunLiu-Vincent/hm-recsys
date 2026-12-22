"""The tick's plain steps: o1-base, o4-ready, o5-shard's LightGBM order, o7-decide.

docs/mlops_v2.md §4.2, §10.

    o1-base      buyers mode (m1's rehearsal): the week's query list and R5's fit are stage 5
                 m0's frozen files of T4, copied from the bootstrap state into the work state at
                 the places part C writes them (recall/<week>/queries.*, search/<week>/r5_factors),
                 each checked by sha256. Part C's query and R5 steps then find them and skip, so
                 no label week is read and R5 is not fitted again (r5_source: frozen). The
                 full-customer base (the customer map's shards, R5's one fit) is v2-s6-m2's.
    o4-ready     whether C, DCNv2's model of the tick's week, is there (v2-s6-m3). The orchestrator
                 lifts what a task inside the loop waits for to the whole loop, so a failed
                 o4-dcn would stop every o5-shard too and leave no LightGBM order to serve. This
                 task runs after o4-dcn even if it failed, the loop waits for it instead, and
                 o6-dcn runs only on its "yes".
    lgb order    the shard's LightGBM Top-12 from its kept scores, by stage 4's order
                 (hmrec.ranking.search_measure.order_by_score), written to a folder of its own
                 (final_test/top12-lightgbm-alone/<shard>): a degraded release serves it when the
                 DCNv2 arm failed (§10). o6's writer makes the same order with the other four.
    o7-decide    reads the state, not the orchestrator's view: "blend" if every shard has its
                 LightGBM order, its DCNv2 scores and its blend's Top-12, "lightgbm" if every shard
                 has its LightGBM order but some lack the other two, "stop" otherwise.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.search_measure import SCORE, order_by_score
from hmrec.tick_v2.bootstrap import copy_entries
from hmrec.tick_v2.layout import DCN_MODEL_DIR as DCN_MODEL
from hmrec.tick_v2.layout import DCN_SCORES_DIR as DCN_SCORES
from hmrec.tick_v2.layout import LGB_SCORES_DIR as LGB_SCORES
from hmrec.tick_v2.records import FileEntry
from hmrec.tick_v2.settings import FrozenEntry
from hmrec.tick_v2.view import TickView
from hmrec.union_search.parts import part_files, part_name

LGB_ALONE = "top12-lightgbm-alone"
BLEND, LIGHTGBM, STOP = "blend", "lightgbm", "stop"
YES, NO = "yes", "no"


def place_rehearsal_inputs(
    entries: Sequence[FrozenEntry], bootstrap_root: Path, work_root: Path, bucket_root: Path
) -> list[FileEntry]:
    """o1-base in buyers mode: the frozen query list and R5 fit; the files placed.

    Copied from the bootstrap into the work state at the same places, each checked by sha256.
    """
    from_bootstrap = [
        FrozenEntry(bootstrap_root.relative_to(bucket_root).as_posix(), entry.path, entry.is_file)
        for entry in entries
    ]
    return copy_entries(from_bootstrap, bucket_root, work_root)


def lgb_alone_folder(view: TickView, shard: str) -> Path:
    """final_test/top12-lightgbm-alone/<shard>/ of the work state."""
    return view.paths.final_test_dir(LGB_ALONE, shard)


def lgb_alone_order(view: TickView, shard: str) -> Path:
    """The shard's LightGBM Top-12 from its kept scores, committed once; its folder."""
    target = lgb_alone_folder(view, shard)
    if output_is_done(target):
        return verified_folder(target)
    scores = verified_folder(view.paths.final_test_dir(LGB_SCORES, shard))
    staging = view.paths.final_test_staging_dir(view.run_id) / shard / LGB_ALONE
    staging.mkdir(parents=True, exist_ok=False)
    k = view.settings.top_k
    for chunk, path in enumerate(part_files(scores)):
        frame = pl.read_parquet(path)
        keys = frame.select(QUERY_ID, ARTICLE_IDX)
        # float64, as stage 5's writer casts the scores (hmrec.final_test.predictions).
        scores = frame[SCORE].to_numpy().astype(np.float64)
        order_by_score(keys, scores, k).write_parquet(staging / part_name(chunk))
    commit_folder(
        staging,
        target,
        {
            "week": shard,
            "order": LIGHTGBM,
            "k": k,
            "from": f"final_test/{LGB_SCORES}/{shard}",
            "run_id": view.run_id,
        },
    )
    return verified_folder(target)


def has_output(folder: Path) -> bool:
    """True if a committed output exists (its record is there)."""
    return folder.with_name(f"{folder.name}.json").exists()


def dcn_ready(work: RecallDiagnosisPaths, week: str) -> str:
    """o4-ready's answer: "yes" if the work state holds C of the tick's week, else "no"."""
    return YES if has_output(work.final_test_dir(DCN_MODEL, week)) else NO


def decide(view: TickView, shards: Sequence[str]) -> str:
    """o7-decide's answer from the state (see the module docstring)."""
    with_lgb = [has_output(lgb_alone_folder(view, shard)) for shard in shards]
    with_dcn = [
        has_output(view.paths.final_test_dir(DCN_SCORES, shard))
        and has_output(view.paths.final_test_dir(f"top12-{BLEND}", shard))
        for shard in shards
    ]
    if shards and all(with_lgb) and all(with_dcn):
        return BLEND
    if shards and all(with_lgb):
        return LIGHTGBM
    return STOP
