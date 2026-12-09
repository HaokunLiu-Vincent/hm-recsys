"""The pre-ranker's models and panels of stage 5 (v2-s5-m0; docs/proposal.md §5.14; LightGBM).

For each target (the rehearsal's V4, then T1-T4), the lock's pre-ranker
(configs/v2/prerank.lock.yaml: LightGBM, run A, 50 trees, 40 negatives, depth 800), checked
against the lock by stage 4's
checked_config, is trained by stage 3's code on the samples of the target's window, each week's
samples read where they are (F4 in stage 3's state, V1-V4 in stage 4's, T1-T3 in m0's own), copied
to the local disk and checked first. Its model goes to prerank_search/m0-models/{target}/ of m0's
state (stage 4's layout, so that stage 4's wide table finds the panel).

The panel of the target is built WITHOUT labels: the model's scores at the lock's trees over the
target's table, the top 300 rows of each query among the rows at the locked depth (score DESC,
article_idx ASC; stage 3's panel_frame over a label-free row layout), with each row's score and
rank, into prerank_search/m0-panels/{target}/. Its checks are label-free: each query holds
min(300, its rows at the depth) rows, ranked 1, 2, ...

The rehearsal (part r-prerank, V4): the model file's sha256 must be stage 4's of V4, and the
panel must equal stage 4's, part for part.

LightGBM side: this module never imports torch.
"""

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from hmrec.final_test import rehearsal
from hmrec.final_test.context import FinalTestRun, week_view
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    blind_fields,
    check_row,
    file_sha256,
    folder_rows,
    write_rows,
)
from hmrec.logging_utils import get_logger
from hmrec.preranking.columns import DEPTH, QUERY_ID
from hmrec.preranking.lgb_panels import panel_frame
from hmrec.preranking.lgb_search import (
    MODEL_FILE,
    block_scores,
    build_dataset,
    lgb_params,
    train_booster,
)
from hmrec.preranking.search_inputs import longest_query, read_index
from hmrec.preranking.search_job import LocalCopies, local_copies, read_table_part
from hmrec.preranking.search_measure import PartRows, query_layout
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.context import RankingRun
from hmrec.ranking.prerank_lgb import checked_config, search_view
from hmrec.ranking.steps import MODELS_RUN, PANELS_RUN
from hmrec.union_search.parts import part_files, part_name

LOGGER = get_logger("final_test.prerank")
SAMPLES, TABLE = "samples", "table"


def sample_folders(run: FinalTestRun, target: str, copies: LocalCopies) -> dict[str, Path]:
    """The local copies of the window's samples, each read from the state that holds it."""
    folders = {}
    for week in run.settings.windows[target]:
        folder = run.prerank_samples_paths(week).prerank_output_dir(week, SAMPLES)
        folders[week] = copies.folder(folder)
    return folders


def train_model(
    run: FinalTestRun, ranking: RankingRun, target: str
) -> tuple[lgb.Booster, dict[str, Any]]:
    """The lock's pre-ranker trained for the target on its window (stage 3's code)."""
    search = search_view(ranking)
    config = checked_config(ranking, search)
    started = time.perf_counter()
    with local_copies() as copies:
        index = read_index(sample_folders(run, target, copies), config.negatives, config.depth)
        read = time.perf_counter() - started
        params = lgb_params(search, config, longest_query(index))
        names = ranking.stage3.columns.of_groups(config.groups)
        dataset = build_dataset(search, index, names, params)
        booster, ends = train_booster(params, dataset, config.num_trees)
    return booster, {"training_weeks": list(run.settings.windows[target]),
                     "config": asdict(config), "read_seconds": read,
                     "train_seconds": ends[-1]}  # fmt: skip


def commit_model(run: FinalTestRun, ranking: RankingRun, target: str) -> Path:
    """The target's model, trained and committed once; its folder."""
    folder = run.paths.prerank_search_dir(MODELS_RUN, target)
    if not output_is_done(folder):
        booster, fields = train_model(run, ranking, target)
        staged = run.paths.prerank_search_staging_dir(run.run_id) / MODELS_RUN / target
        staged.mkdir(parents=True, exist_ok=False)
        booster.save_model(str(staged / MODEL_FILE))
        blind = any(run.manifest.get(week).phase == "T" for week in run.settings.windows[target])
        commit_folder(
            staged,
            folder,
            dict(
                blind_fields(
                    {**fields, "run": MODELS_RUN, "target": target, "run_id": run.run_id}, blind
                )
            ),
        )
    return verified_folder(folder)


def label_free_rows(keys: pl.DataFrame) -> PartRows:
    """A part's row layout with no label.

    It holds what stage 3's panel_frame reads (the query rows, the articles, the depth); the
    label columns are all False and are never read.
    """
    query_ids = keys[QUERY_ID].to_numpy()
    query_row, position, longest = query_layout(query_ids)
    size = query_ids.size
    return PartRows(
        keys["article_idx"].to_numpy().astype(np.int64),
        keys[DEPTH].to_numpy(),
        query_row,
        position,
        longest,
        np.zeros(size, dtype=bool),
        np.zeros(size, dtype=bool),
        np.ones(size),
        np.zeros(size, dtype=bool),
    )


def panel_counts(keys: pl.DataFrame, depth: int, cut: int) -> int:
    """The rows the part's panel must hold: min(cut, the query's rows at the depth), summed."""
    at_depth = keys.filter(pl.col(DEPTH) <= depth).group_by(QUERY_ID).len()
    return int(at_depth["len"].clip(upper_bound=cut).sum())


def commit_panel(run: FinalTestRun, ranking: RankingRun, week: str, model: Path) -> Path:
    """The week's panel, written without labels and checked; its folder."""
    folder = run.paths.prerank_search_dir(PANELS_RUN, week)
    if output_is_done(folder):
        return verified_folder(folder)
    lock = ranking.prerank_lock
    booster = lgb.Booster(model_file=str(model / MODEL_FILE))
    staged = run.paths.prerank_search_staging_dir(run.run_id) / PANELS_RUN / week
    staged.mkdir(parents=True, exist_ok=False)
    names = list(lock.columns)
    tables = part_files(verified_folder(run.paths.prerank_output_dir(week, TABLE)))
    for chunk, path in enumerate(tables):
        keys, values = read_table_part(path, names)
        (scores,), _ = block_scores(booster, values, [lock.model.trees], run.base.num_threads)
        panel = panel_frame(keys, label_free_rows(keys), scores, (lock.model.depth, lock.cut))
        expected = panel_counts(keys, lock.model.depth, lock.cut)
        ranks_ok = (
            panel.group_by(QUERY_ID)
            .agg((pl.col("rank").cast(pl.Int64) == pl.int_range(1, pl.len() + 1)).all())["rank"]
            .all()
        )
        if panel.height != expected or not ranks_ok:
            raise ValueError(f"{week} part {chunk}: the panel holds {panel.height} rows, expected "
                             f"{expected}, or its ranks are not 1, 2, ...")  # fmt: skip
        panel.write_parquet(staged / part_name(chunk))
    commit_folder(staged, folder, {"week": week, "model_sha256": file_sha256(model / MODEL_FILE),
                                   "trees": lock.model.trees, "depth": lock.model.depth,
                                   "cut": lock.cut, "run_id": run.run_id})  # fmt: skip
    return verified_folder(folder)


def check_rehearsal(run: FinalTestRun, part: str, model: Path, panel: Path) -> list[dict[str, str]]:
    """r-prerank: the model's sha256 is stage 4's of V4 and the panel equals stage 4's.

    Raises:
        ValueError: Otherwise.
    """
    week = run.settings.rehearsal_week
    theirs = run.state("ranking")
    their_model = theirs.prerank_search_dir(MODELS_RUN, week)
    expected = str(output_record(verified_folder(their_model))["files"][MODEL_FILE])
    found = file_sha256(model / MODEL_FILE)
    if found != expected:
        raise ValueError(f"r-prerank: the pre-ranker of V4 has sha256 {found}, stage 4's "
                         f"{expected}")  # fmt: skip
    detail = rehearsal.compare_folders(panel, theirs.prerank_search_dir(PANELS_RUN, week), (), 0.0)
    return [
        check_row(part, week, "prerank_model", f"sha256 {found} = stage 4's"),
        check_row(part, week, "panel", detail),
    ]


def run_prerank_part(run: FinalTestRun, part: str) -> None:
    """r-prerank (V4) or prerank-T (T1-T4 in order: each model's window is ready before it)."""
    files, checks = [], []
    for week in run.settings.part(part).weeks:
        ranking, _ = week_view(run, week)
        model = commit_model(run, ranking, week)
        panel = commit_panel(run, ranking, week, model)
        files += folder_rows(part, "prerank_model", week, model, run.paths.state_root)
        files += folder_rows(part, "panel", week, panel, run.paths.state_root)
        if run.is_rehearsal_week(week):
            checks += check_rehearsal(run, part, model, panel)
        else:
            checks.append(check_row(part, week, "panel", "300 rows a query at depth 800, ranked"))
        LOGGER.info("%s: the pre-ranker and the panel of %s", part, week)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
