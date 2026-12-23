"""Full-customer mode on the torch side: o1-base, and o5-shard's candidates, week and wide steps.

docs/mlops_v2.md §4.2, §5 (v2-s6-m2). Every step is part C's, stage 3's or stage 4's code,
unchanged, on the tick's view; a shard is a week of its own for that code (hmrec.tick_v2.view.
shard_view), as v2-s5-m2 made a shard of K one. Only the models are named here, because a shard's
week is not the week its models predict (the tick's models predict the tick's week). This is
v2-s5-m2's composition (hmrec.kaggle.base and shard_torch), written again because the tick may not
import hmrec.kaggle; it computes no value of its own.

    o1-base      the tick's week's query list of EVERY customer of the state's list and R5's ONE
                 fit at the anchor by part C's step (implicit's ALS on several threads is not
                 bit-reproducible on Linux, so it is fitted once and every shard reads it); then
                 each shard's query list and its rows of the fit (hmrec.vectors.select_users: the
                 same numbers, no refit); the shards' table results/shards.csv, written once
    candidates   R6's vectors from the work state's checkpoint that predicts the tick's week
                 (stage 5's kept_r6_vectors), then the lock's channels by part C's step (R5 reads
                 the shard's rows of the fit)
    week         R12's vectors from the work state's R12 checkpoint (stage 4's step with the model
                 named, on the CPU), R4's source, the lookups and the table at depth 800 (stage 3's
                 and stage 4's steps); no samples (no label)
    wide         stage 4's wide table of the shard's panel

A chain's checkpoint is opened only after it named the week it should (hmrec.tick_v2.chain_weeks,
v2-s6-m5). Each step is skipped if its output is committed. No label is read. This module loads
torch and never lightgbm (AGENTS.md §5).
"""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from hmrec.csv_records import append_row
from hmrec.final_test.candidates import candidates_view, kept_r6_vectors
from hmrec.final_test.chains import located
from hmrec.final_test.context import frozen_view, week_view
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.models import load_r12_model, r12_config, r12_tables
from hmrec.frozen_candidates.steps import (
    QUERIES_STEP,
    R5_FACTORS_STEP,
    R6_VECTORS_STEP,
    trained_week,
)
from hmrec.frozen_candidates.week import (
    WALS_SOURCE,
    StepOutput,
    generation_row,
    record_step,
    require_week,
    run_week_step,
    step_is_done,
    v1_inputs,
    write_queries,
)
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.paths import RecallDiagnosisPaths
from hmrec.preranking.context import PrerankRun, r12_chain
from hmrec.preranking.sources import R12_VECTORS, stage_folder, week_queries
from hmrec.preranking.week import (
    GENERATION_COLUMNS,
    GENERATION_TABLE,
    StepResult,
    folder_bytes,
    lookups_step,
    r4_source_step,
)
from hmrec.preranking.week import generation_row as table_generation_row
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file, verified_folder
from hmrec.ranking.records import write_once
from hmrec.ranking.week import table_step
from hmrec.recall.build import twotower_chunks
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_v2.sequential.infer import save_sequence_vectors
from hmrec.recall_v2.sequential.infer import week_vectors as r12_week_vectors
from hmrec.tick_v2.chain_weeks import require_own
from hmrec.tick_v2.settings import file_sha256
from hmrec.tick_v2.shards import (
    SHARD_COLUMNS,
    TABLE_STEPS,
    query_list,
    shard_candidate_steps,
    shard_row,
    shards_table_file,
)
from hmrec.tick_v2.view import TickView, chain_location, shard_view
from hmrec.vectors import UserItemVectors, load_vectors, save_vectors, select_users

LOGGER = get_logger("tick_v2.shards_torch")
CPU = "cpu"


# ---------------------------------------------------------------- o1-base


def staged_folder(view: FrozenRun, week: str, step: str) -> Path:
    """A new staging folder of the run for one step of one week."""
    staged = view.paths.search_staging_dir(view.run_id) / week / step
    staged.mkdir(parents=True, exist_ok=False)
    return staged


def write_query_list(view: FrozenRun, week: str, customers: np.ndarray, base: int) -> int:
    """The week's query list of every given customer, written and recorded once; its size.

    Args:
        view: Part C's context whose week it is.
        week: The tick's week or a shard.
        customers: int32 [n], the week's customer_idx, sorted.
        base: The query_id of customer_idx 0.

    Returns:
        The queries written, or -1 if the list was written before (skipped).
    """
    if step_is_done(view, week, QUERIES_STEP):
        LOGGER.info("%s: the query list was written before", week)
        return -1
    fold = view.manifest.get(week)
    started = time.perf_counter()
    queries = query_list(customers, fold, base)
    output = write_queries(
        view,
        fold,
        queries,
        staged_folder(view, week, QUERIES_STEP),
        f"every customer of the week ({queries.height}); no label",
    )
    cost = (time.perf_counter() - started, read_process_peak_memory().process_max_rss_gb)
    row = generation_row(view, week, QUERIES_STEP, output, cost)
    record_step(view, week, QUERIES_STEP, row, output.output)
    return queries.height


def write_r5_rows(
    view: FrozenRun, week: str, customers: np.ndarray, fit: tuple[UserItemVectors, str, str]
) -> int:
    """A shard's rows of the tick's R5 fit (its customers, every article), committed once.

    fit: (the fit's factors, where they lie, the sha256 of the fit's record): the shard's record
    names the fit by that sha256 (consistency check 4 of docs/mlops_v2.md §8.3).

    Returns:
        The customers with a row, or -1 if the rows were written before (skipped).
    """
    if step_is_done(view, week, R5_FACTORS_STEP):
        LOGGER.info("%s: R5's rows were written before", week)
        return -1
    vectors, source, fit_record_sha256 = fit
    started = time.perf_counter()
    kept = select_users(vectors, customers)
    staged = staged_folder(view, week, R5_FACTORS_STEP)
    save_vectors(kept, staged, WALS_SOURCE, week, None, overwrite=False)
    target = view.paths.search_week_dir(week) / R5_FACTORS_STEP
    users = int(kept.user_customer_idx.size)
    items = int(kept.item_article_idx.size)
    commit_folder(
        staged,
        target,
        {
            "fold": week,
            "users": users,
            "items": items,
            "rows_of": source,
            "fit_record_sha256": fit_record_sha256,
            "run_id": view.run_id,
        },
    )
    detail = f"{users} customers' rows of {source}; no refit"
    output = StepOutput(target, None, items, users, detail)
    cost = (time.perf_counter() - started, read_process_peak_memory().process_max_rss_gb)
    row = generation_row(view, week, R5_FACTORS_STEP, output, cost)
    record_step(view, week, R5_FACTORS_STEP, row, target)
    return users


def fit_week(view: TickView, customers: np.ndarray, base: int) -> tuple[UserItemVectors, str]:
    """The tick's week's query list of every customer, and R5's one fit at its anchor.

    Returns:
        (the fit's factors, the sha256 of the fit's record).
    """
    week = view.tick.week
    frozen = frozen_view(view, (week,), view.settings.windows[week][-1])
    write_query_list(frozen, week, customers, base)
    run_week_step(frozen, week, R5_FACTORS_STEP)
    folder = verified_folder(frozen.paths.search_week_dir(week) / R5_FACTORS_STEP)
    record = file_sha256(RecallDiagnosisPaths.r6_record_file(folder))
    return load_vectors(folder, WALS_SOURCE, week), record


Fit = tuple[UserItemVectors, str, str]


def base_shard(
    view: TickView, shard: str, customers: np.ndarray, settings: tuple[int, str, Fit]
) -> dict[str, str]:
    """One shard's query list and R5 rows; its row of the shards' table.

    Args:
        view: The tick's view.
        shard: The shard.
        customers: int32 [n], the shard's customers, sorted.
        settings: (the query base, the shards' phase, (the fit, where it lies)).

    Raises:
        ValueError: If the committed query list is not the shard's customers.
    """
    base, phase, fit = settings
    sview = candidates_view(shard_view(view, shard, phase), shard)
    write_query_list(sview, shard, customers, base)
    committed = read_week_queries(sview.paths, shard)["customer_idx"].to_numpy()
    if not np.array_equal(committed, customers):
        raise ValueError(f"{shard}: the committed query list is not the shard's customers")
    write_r5_rows(sview, shard, customers, fit)
    folder = verified_folder(sview.paths.search_week_dir(shard) / R5_FACTORS_STEP)
    users = load_vectors(folder, WALS_SOURCE, shard).user_customer_idx.size
    return shard_row(shard, customers, int(users), base)


def full_base(
    view: TickView, customers: np.ndarray, shards: dict[str, np.ndarray], query: tuple[int, str]
) -> Path:
    """o1-base in full-customer mode (see the module docstring); the shards' table.

    Args:
        view: The tick's view.
        customers: int32 [n], the state's customer list, sorted.
        shards: Each shard's customers, in order (hmrec.tick_v2.shards.shard_customers).
        query: (the week's query base, the shards' phase).

    Raises:
        ValueError: If the shards do not partition the list.
    """
    base, phase = query
    joined = np.concatenate(list(shards.values()))
    if not np.array_equal(joined, customers):
        raise ValueError("the shards do not partition the state's customer list")
    torch.set_num_threads(view.base.num_threads)
    fit, fit_record_sha256 = fit_week(view, customers, base)
    source = (
        f"{view.tick.work_state}/search/{view.tick.week}/{R5_FACTORS_STEP} (the tick's one fit)"
    )
    rows = [
        base_shard(view, shard, members, (base, phase, (fit, source, fit_record_sha256)))
        for shard, members in shards.items()
    ]
    table = shards_table_file(view.paths.state_root)
    if not table.exists():
        write_once(table, SHARD_COLUMNS, rows)
    return table


# ---------------------------------------------------------------- o5-shard's torch steps


def r6_vectors_step(view: TickView, shard: str) -> None:
    """R6's vectors of the shard from the work state's R6 checkpoint, recorded as part C does."""
    cview = candidates_view(view, shard)
    require_week(cview, shard)
    if step_is_done(cview, shard, R6_VECTORS_STEP):
        LOGGER.info("%s %s: recorded by an earlier run; skipped", shard, R6_VECTORS_STEP)
        return
    torch.set_num_threads(cview.base.num_threads)
    require_own(view, "r6")
    file, sha256, _ = located(view, chain_location(view, "r6"))
    staged = staged_folder(cview, shard, R6_VECTORS_STEP)
    started = time.perf_counter()
    output = kept_r6_vectors(cview, shard, staged, (file, sha256))
    cost = (time.perf_counter() - started, read_process_peak_memory().process_max_rss_gb)
    row = generation_row(cview, shard, R6_VECTORS_STEP, output, cost)
    record_step(cview, shard, R6_VECTORS_STEP, row, output.output)


def full_candidate_step(view: TickView, shard: str, step: str) -> None:
    """One step of a shard's candidates in THIS process (`view` is the shard's view).

    Raises:
        ValueError: If the step is not one of the shard's candidate steps.
    """
    if step not in shard_candidate_steps(view.m0.stage3.lock):
        raise ValueError(f"{step} is not a candidate step of {shard}")
    if step == R6_VECTORS_STEP:
        r6_vectors_step(view, shard)
        return
    run_week_step(candidates_view(view, shard), shard, step)


def r12_vectors_step(
    view: TickView, prerank: PrerankRun, shard: str, model: tuple[Path, str]
) -> StepResult:
    """R12's vectors of the shard from the model named, on the CPU (stage 4's step).

    Args:
        view: The shard's view.
        prerank: Stage 3's context of the shard.
        shard: The shard.
        model: (the model file, its sha256).
    """
    file, sha256 = model
    frozen = replace(frozen_view(view, (shard,), trained_week(view.manifest, shard)), device=CPU)
    config, tables = r12_config(frozen, r12_chain(view.m0.lock)), r12_tables(frozen)
    loaded = load_r12_model(frozen, config, tables, file, sha256)
    features = items_to_device(tables.items, torch.device(CPU))
    queries = week_queries(prerank, shard)
    inputs = v1_inputs(frozen, view.manifest.get(shard))
    with torch.no_grad():
        vectors = r12_week_vectors(
            loaded, features, queries, inputs, twotower_chunks(view.base).encode_queries
        )
    staged = stage_folder(prerank, R12_VECTORS)
    staged.rmdir()  # save_sequence_vectors makes the folder itself
    save_sequence_vectors(vectors, staged, shard)
    users = int(vectors.user_vectors.shape[0])
    target = prerank.paths.prerank_output_dir(shard, R12_VECTORS)
    name = f"{file.parent.name}/{file.name}"
    record = {"fold": shard, "model": name, "model_sha256": sha256, "users": users}
    commit_folder(staged, target, {**record, "run_id": view.run_id})
    return StepResult(users, users, folder_bytes(target), name)


def full_week_step(view: TickView, shard: str, step: str) -> None:
    """One step of a shard's pre-ranking sources and table in THIS process (the shard's view).

    Raises:
        ValueError: If the step is not one of TABLE_STEPS.
    """
    if step not in TABLE_STEPS:
        raise ValueError(f"{step} is not a step of {shard}'s table: {TABLE_STEPS}")
    ranking, prerank = week_view(view, shard)
    if output_is_done(prerank.paths.prerank_output_dir(shard, step)):
        LOGGER.info("%s %s: done before, skipped", shard, step)
        return
    torch.set_num_threads(view.base.num_threads)
    started = time.perf_counter()
    if step == "r12_vectors":
        require_own(view, "r12")
        file, sha256, _ = located(view, chain_location(view, "r12"))
        result = r12_vectors_step(view, prerank, shard, (file, sha256))
    elif step == "r4_source":
        result = r4_source_step(prerank, shard)
    elif step == "lookups":
        result = lookups_step(prerank, shard)
    else:
        result = table_step(ranking, prerank, shard)
    seconds = time.perf_counter() - started
    row = table_generation_row(prerank, shard, step, result, seconds)
    append_row(part_table_file(prerank.paths, GENERATION_TABLE, shard), GENERATION_COLUMNS, row)
    LOGGER.info("%s %s: %.1f s (%s)", shard, step, seconds, result.detail)


# ---------------------------------------------------------------- the exact check of §7


def place_check_inputs(view: TickView, t4_work_key: str, frozen_queries: tuple[str, str]) -> None:
    """The check's inputs in the check state: T4 in buyers mode from the T4 tick's own fit.

    docs/mlops_v2.md §7: the exact check builds T4's buyers-mode table, wide table and samples from
    the full-customer T4 tick's own R5 factors and models. `view` is a view of T4 on the check
    state (the state's first-tick view: the chains start from the bootstrap's checkpoints, which the
    T4 tick also used). Placed once each (a placed file or folder is skipped):

        recall/T4/queries.*                  stage 5 m0's frozen T4 query list (T4's buyers; a
                                             file, no label read), checked by sha256
        search/T4/r5_factors                 the buyers' rows of the T4 tick's ONE fit (no refit)
        chains/<chain>/T3                    the bootstrap's checkpoints that predict T4 (c4's copy)
        prerank_search/m0-models/T4          the T4 tick's pre-ranker, checked by sha256

    Args:
        view: The view of T4 on the check state.
        t4_work_key: The T4 tick's work state ("states/<pipeline>-20200916-a<n>").
        frozen_queries: (the frozen state, the query list's path in it).
    """
    from hmrec.tick_v2.bootstrap import copy_entries  # noqa: PLC0415
    from hmrec.tick_v2.settings import FrozenEntry  # noqa: PLC0415
    from hmrec.tick_v2.steps_torch import copy_bootstrap_checkpoint  # noqa: PLC0415

    week, bucket_root = view.tick.week, view.paths.state_root.parent.parent
    cview = candidates_view(view, week)
    state, file = frozen_queries
    if not step_is_done(cview, week, QUERIES_STEP):
        copy_entries([FrozenEntry(state, file, True)], bucket_root, view.paths.state_root)
    fit_folder = verified_folder(bucket_root / t4_work_key / "search" / week / R5_FACTORS_STEP)
    fit = load_vectors(fit_folder, WALS_SOURCE, week)
    buyers = read_week_queries(cview.paths, week)["customer_idx"].to_numpy()
    source = f"{t4_work_key}/search/{week}/{R5_FACTORS_STEP} (the T4 tick's one fit)"
    record_sha = file_sha256(RecallDiagnosisPaths.r6_record_file(fit_folder))
    write_r5_rows(cview, week, np.sort(buyers), (fit, source, record_sha))
    for chain in ("r6", "r12"):
        copy_bootstrap_checkpoint(view, chain)
    model = f"prerank_search/m0-models/{week}"
    if not RecallDiagnosisPaths.r6_record_file(view.paths.state_root / model).exists():
        copy_entries([FrozenEntry(t4_work_key, model, False)], bucket_root, view.paths.state_root)
