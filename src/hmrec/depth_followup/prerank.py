"""The pre-ranker's models and panels of v2-s5-m3 at the view's depth (§5.16; LightGBM side).

docs/proposal.md §5.16. The lock's pre-ranker (configs/v2/prerank.lock.yaml: LightGBM, run A, its
38 columns, 50 trees, 40 negatives), checked against the lock by stage 4's checked_config, with
ONLY its depth replaced by the view's (1,500, or 800 in the control check):

    prerank-V, prerank-T, c-prerank-V4
        for each target in order, the model trained by stage 3's code on the samples of the
        target's window, each week's samples read where the view puts them, and the target's
        panel built without labels by stage 5's commit_panel (the top 300 of each query among the
        rows at the view's depth, score DESC, article_idx ASC)
    panels-F
        run A's own models at 1,500 (added-A, the lock's source, trained to 300 trees with
        deterministic training) read at the lock's 50 trees give the panels of F1-F4. The reuse
        is checked first: F4's model is trained again at 1,500 to 50 trees by this module, and
        its scores of every row of F4's table equal added-A's, bit for bit (one block of 50
        trees each); otherwise m3 stops (the user's point 2 of 2026-12-16)

The control check (c-prerank-V4): the model's sha256 is stage 4's of V4 and the panel equals
stage 4's, part for part.

LightGBM side: this module never imports torch.
"""

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from hmrec.depth_followup.context import PRERANK, PRERANK_SEARCH, DepthRun, DepthView
from hmrec.depth_followup.records import CHECKS, FILES, TIMING
from hmrec.final_test import rehearsal
from hmrec.final_test.context import week_view
from hmrec.final_test.prerank import commit_panel, label_free_rows, panel_counts
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    FILE_COLUMNS,
    TIMING_COLUMNS,
    blind_fields,
    check_row,
    file_sha256,
    folder_rows,
    write_rows,
)
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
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
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.context import RankingRun, read_lock_document
from hmrec.ranking.prerank_lgb import checked_config, search_view
from hmrec.ranking.steps import MODELS_RUN, PANELS_RUN
from hmrec.union_search.parts import part_files, part_name

LOGGER = get_logger("depth_followup.prerank")
SAMPLES, TABLE = "samples", "table"
REUSE_CHECK_RUN = "m3-reuse-check"
F_PHASE, T_PHASE = "F", "T"


def sample_folders(view: DepthView, window: tuple[str, ...], copies: LocalCopies) -> dict[
    str, Path
]:  # fmt: skip
    """The local copies of a window's samples, each read from the state the view names."""
    folders = {}
    for week in window:
        folder = view.prerank_samples_paths(week).prerank_output_dir(week, SAMPLES)
        folders[week] = copies.folder(folder)
    return folders


def train_model(view: DepthView, ranking: RankingRun, window: tuple[str, ...]) -> tuple[
    lgb.Booster, dict[str, Any]
]:  # fmt: skip
    """The lock's pre-ranker at the view's depth, trained on a window (stage 3's code)."""
    search = search_view(ranking)
    config = replace(checked_config(ranking, search), depth=view.depth)
    with local_copies() as copies:
        index = read_index(sample_folders(view, window, copies), config.negatives, config.depth)
        params = lgb_params(search, config, longest_query(index))
        names = ranking.stage3.columns.of_groups(config.groups)
        dataset = build_dataset(search, index, names, params)
        booster, ends = train_booster(params, dataset, config.num_trees)
    return booster, {"training_weeks": list(window), "depth": view.depth,
                     "lambdarank_truncation_level": longest_query(index),
                     "train_seconds": ends[-1]}  # fmt: skip


def commit_model(view: DepthView, ranking: RankingRun, target: str) -> Path:
    """The target's model, trained and committed once; its folder (blind if a T week trains it)."""
    folder = view.paths.prerank_search_dir(MODELS_RUN, target)
    if not output_is_done(folder):
        window = view.settings.windows[target]
        booster, fields = train_model(view, ranking, window)
        staged = view.paths.prerank_search_staging_dir(view.run_id) / MODELS_RUN / target
        staged.mkdir(parents=True, exist_ok=False)
        booster.save_model(str(staged / MODEL_FILE))
        blind = any(view.phase(week) == T_PHASE for week in window)
        fields = {**fields, "run": MODELS_RUN, "target": target, "run_id": view.run_id}
        commit_folder(staged, folder, dict(blind_fields(fields, blind)))
    return verified_folder(folder)


def control_checks(view: DepthView, part: str, week: str, model: Path, panel: Path) -> list[
    dict[str, str]
]:  # fmt: skip
    """c-prerank-V4: the model's sha256 is stage 4's and the panel equals stage 4's.

    Raises:
        ValueError: Otherwise.
    """
    theirs = view.frozen_paths(week)
    their_model = verified_folder(theirs.prerank_search_dir(MODELS_RUN, week))
    expected = str(output_record(their_model)["files"][MODEL_FILE])
    found = file_sha256(model / MODEL_FILE)
    if found != expected:
        raise ValueError(f"the control pre-ranker of {week} has sha256 {found}, stage 4's "
                         f"{expected}")  # fmt: skip
    detail = rehearsal.compare_folders(panel, theirs.prerank_search_dir(PANELS_RUN, week), (), 0.0)
    return [check_row(part, week, "prerank_model", f"sha256 {found} = stage 4's"),
            check_row(part, week, "panel", f"equal to stage 4's: {detail}")]  # fmt: skip


def timing_row(view: DepthView, part: str, week: str, step: str, seconds: float) -> dict[str, str]:
    """One row of depth_timing: the seconds of a step of one target (the cost of depth).

    "prerank_model": reading the window's samples, the Dataset and the training (a model that
    was committed before takes no time); "panel": reading the target's table, scoring it at the
    lock's trees and cutting the panel.
    """
    return {"part": part, "week": week, "step": step, "seconds": repr(seconds),
            "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
            "machine_type": view.runtime.machine_type, "num_threads": str(view.base.num_threads),
            "git_commit": view.stamp.git_commit}  # fmt: skip


def run_prerank_part(run: DepthRun, part: str) -> None:
    """prerank-V, prerank-T (each target in order) or c-prerank-V4."""
    view = run.view(part)
    files, checks, timing = [], [], []
    for week in run.settings.part(part).weeks:
        ranking, _ = week_view(view, week)
        started = time.perf_counter()
        model = commit_model(view, ranking, week)
        timing.append(timing_row(view, part, week, "prerank_model", time.perf_counter() - started))
        started = time.perf_counter()
        panel = commit_panel(view, ranking, week, model)
        timing.append(timing_row(view, part, week, "panel", time.perf_counter() - started))
        files += folder_rows(part, "prerank_model", week, model, run.paths.state_root)
        files += folder_rows(part, "panel", week, panel, run.paths.state_root)
        if view.control:
            checks += control_checks(view, part, week, model, panel)
        else:
            detail = f"min(300, rows at {view.depth}) rows a query, ranked"
            checks.append(check_row(part, week, "panel", detail))
        LOGGER.info("%s: the pre-ranker and the panel of %s at depth %d", part, week, view.depth)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
    write_rows(run.results, TIMING, part, TIMING_COLUMNS, timing)


# ---------------------------------------------------------------- panels-F


def source_model(view: DepthView, ranking: RankingRun, week: str) -> lgb.Booster:
    """Run A's own model of an F week at 1,500 (the lock's source), its folder verified."""
    source = str(read_lock_document(ranking)["choice"]["source"])
    folder = view.state(PRERANK_SEARCH).prerank_search_dir(source, week)
    return lgb.Booster(model_file=str(verified_folder(folder) / MODEL_FILE))


def reuse_check_model(view: DepthView, ranking: RankingRun, week: str) -> lgb.Booster:
    """F4's model trained again at 1,500 to the lock's trees, on the lock's window of F4."""
    window = tuple(read_lock_document(ranking)["sampling"]["training_window"]["targets"][week])
    folder = view.paths.prerank_search_dir(REUSE_CHECK_RUN, week)
    if not output_is_done(folder):
        booster, fields = train_model(view, ranking, window)
        staged = view.paths.prerank_search_staging_dir(view.run_id) / REUSE_CHECK_RUN / week
        staged.mkdir(parents=True, exist_ok=False)
        booster.save_model(str(staged / MODEL_FILE))
        commit_folder(staged, folder, {**fields, "run": REUSE_CHECK_RUN, "target": week,
                                       "run_id": view.run_id})  # fmt: skip
    return lgb.Booster(model_file=str(verified_folder(folder) / MODEL_FILE))


def f_panel(view: DepthView, ranking: RankingRun, week: str, check: lgb.Booster | None) -> (
    tuple[Path, str]
):  # fmt: skip
    """An F week's panel at 1,500 from run A's model at 50 trees; with `check`, the reuse check.

    Raises:
        ValueError: If the trained-again model's scores differ from run A's on any row, or a
            panel part does not hold min(300, its rows at the depth) rows a query.
    """
    lock = ranking.prerank_lock
    folder = view.paths.prerank_search_dir(PANELS_RUN, week)
    write = not output_is_done(folder)
    if not write and check is None:
        return verified_folder(folder), "committed before"
    booster = source_model(view, ranking, week)
    tables = part_files(verified_folder(view.state(PRERANK).prerank_output_dir(week, TABLE)))
    staged = view.paths.prerank_search_staging_dir(view.run_id) / PANELS_RUN / week
    if write:
        staged.mkdir(parents=True, exist_ok=False)
    rows = 0
    for chunk, path in enumerate(tables):
        keys, values = read_table_part(path, list(lock.columns))
        (scores,), _ = block_scores(booster, values, [lock.model.trees], view.base.num_threads)
        if check is not None:
            (again,), _ = block_scores(check, values, [lock.model.trees], view.base.num_threads)
            if not np.array_equal(scores, again):
                raise ValueError(f"{week} part {chunk}: the model trained again at 1,500 differs "
                                 "from run A's at 50 trees: m3 stops")  # fmt: skip
        rows += keys.height
        if not write:
            continue
        panel = panel_frame(keys, label_free_rows(keys), scores, (lock.model.depth, lock.cut))
        if panel.height != panel_counts(keys, lock.model.depth, lock.cut):
            raise ValueError(f"{week} part {chunk}: the panel holds {panel.height} rows")
        panel.write_parquet(staged / part_name(chunk))
    if write:
        commit_folder(staged, folder, {"week": week, "source": "run A at 1,500 (added-A), read "
                                       f"at {lock.model.trees} trees", "depth": lock.model.depth,
                                       "cut": lock.cut, "run_id": view.run_id})  # fmt: skip
    detail = f"the reuse check passed on {rows} rows" if check is not None else "from run A"
    return verified_folder(folder), detail


def run_panels_f(run: DepthRun, part: str) -> None:
    """panels-F: the reuse check on F4 first, then the panels of F1-F4 at 1,500."""
    view = run.view(part)
    weeks = run.settings.part(part).weeks
    files, checks, timing = [], [], []
    check_week = weeks[-1]
    ranking, _ = week_view(view, check_week)
    started = time.perf_counter()
    check = reuse_check_model(view, ranking, check_week)
    timing.append(timing_row(view, part, check_week, "reuse_check_model",
                             time.perf_counter() - started))  # fmt: skip
    for week in (check_week, *weeks[:-1]):
        ranking, _ = week_view(view, week)
        started = time.perf_counter()
        folder, detail = f_panel(view, ranking, week, check if week == check_week else None)
        # F4's panel step also scores its table with the trained-again model (the check).
        timing.append(timing_row(view, part, week, "panel", time.perf_counter() - started))
        files += folder_rows(part, "panel", week, folder, run.paths.state_root)
        checks.append(check_row(part, week, "panel", detail))
        LOGGER.info("%s: the panel of %s at 1,500 (%s)", part, week, detail)
    model = view.paths.prerank_search_dir(REUSE_CHECK_RUN, check_week)
    files += folder_rows(part, "reuse_check_model", check_week, model, run.paths.state_root)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
    write_rows(run.results, TIMING, part, TIMING_COLUMNS, timing)
