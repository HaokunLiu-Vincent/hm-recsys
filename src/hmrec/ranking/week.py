"""One week of v2-s4-m0: its sources, its table at the locked depth, its samples (torch side).

docs/proposal.md §5.10, items 2 and 3. One CPU job per week (scripts/v2_rank_week.py; up to
three side by side on stage 4's state, each writing only its own week's files and tables). Each
step runs in its own process and is skipped if its output's record exists. The steps:

    r12_vectors  R12's vectors of the week from the chain model that predicts it: stage 4's
                 chain (hmrec.ranking.chain) for a V week, stage 3's for the check's week F4
    r4_source    R4's seeds and kept neighbours (stage 3's step)
    lookups      the article, customer and affinity lookups (stage 3's step)
    table        the pre-ranking table at the locked depth (hmrec.ranking.vpath), no label read
    samples      the week's labels (the read recorded first), then the pre-ranker's samples by
                 the lock's sampling (hmrec.ranking.vpath)
    check        F4 only: the table and samples against stage 3's (hmrec.ranking.check)

Every output goes to prerank/{week}/ of stage 4's state, and every step appends a row to
prerank_generation_{week}.csv there (stage 3's record). Stage 3's code runs through
hmrec.ranking.context.prerank_view.
"""

import time
from pathlib import Path

import polars as pl
import torch

from hmrec.csv_records import append_row
from hmrec.eval.label_access import RANK_CHECK_LABELS_PURPOSE, RANK_PRERANK_LABELS_PURPOSE
from hmrec.frozen_candidates.models import load_r12_model, r12_config, r12_tables
from hmrec.frozen_candidates.steps import week_model
from hmrec.frozen_candidates.week import v1_inputs
from hmrec.logging_utils import get_logger
from hmrec.preranking.columns import DEPTH, QUERY_ID, check_frame
from hmrec.preranking.context import R12_CHAIN, PrerankRun, r12_chain
from hmrec.preranking.samples import label_flags
from hmrec.preranking.search_inputs import row_filter
from hmrec.preranking.sources import R12_VECTORS, stage_folder, week_queries
from hmrec.preranking.table import NO_ROWS, dot_check, table_rows
from hmrec.preranking.week import (
    GENERATION_COLUMNS,
    GENERATION_TABLE,
    R5,
    R6,
    SAMPLES,
    TABLE,
    StepResult,
    channel_folders,
    check_dots,
    chunk_pairs,
    folder_bytes,
    generation_row,
    lookups_step,
    r4_source_step,
    week_sources,
    write_part,
)
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file, verified_folder
from hmrec.ranking.answers import week_answers
from hmrec.ranking.check import (
    CHECK_COLUMNS,
    ColumnCheck,
    add_part,
    allowances,
    check_rows,
    failed,
)
from hmrec.ranking.context import RankingRun, chain_view, prerank_view, read_lock_document
from hmrec.ranking.steps import CHECK_STEP, week_steps
from hmrec.ranking.trace import SOURCES, source_folders, table_sources
from hmrec.ranking.vpath import sample_part, table_part
from hmrec.recall.build import twotower_chunks
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.recall_v2.sequential.infer import save_sequence_vectors
from hmrec.recall_v2.sequential.infer import week_vectors as r12_week_vectors
from hmrec.union_search.parts import part_files

LOGGER = get_logger("ranking.week")
CHECK_TABLE = "check"  # check_{week}.csv
CPU = "cpu"


def r12_vectors_step(run: RankingRun, view: PrerankRun, week: str) -> StepResult:
    """R12's vectors of the week from the chain model that predicts it (on the CPU)."""
    model_paths = run.prerank_paths if week in run.settings.f_weeks else run.paths
    model_view = chain_view(run, model_paths)
    chain = r12_chain(run.lock)
    file, sha256 = week_model(model_view, R12_CHAIN, week)
    config = r12_config(model_view, chain)
    tables = r12_tables(model_view)
    model = load_r12_model(model_view, config, tables, file, sha256)
    features = items_to_device(tables.items, torch.device(CPU))
    queries = week_queries(view, week)
    with torch.no_grad():
        inputs = v1_inputs(model_view, run.manifest.get(week))
        vectors = r12_week_vectors(
            model, features, queries, inputs, twotower_chunks(run.base).encode_queries
        )
    staged = stage_folder(view, R12_VECTORS)
    staged.rmdir()  # save_sequence_vectors makes the folder itself
    save_sequence_vectors(vectors, staged, week)
    users = int(vectors.user_vectors.shape[0])
    model_name = f"{model_paths.state_root.name}:{file.parent.name}/{file.name}"
    target = view.paths.prerank_output_dir(week, R12_VECTORS)
    commit_folder(staged, target, {"fold": week, "model": model_name, "model_sha256": sha256,
                                   "users": users, "run_id": run.run_id})  # fmt: skip
    return StepResult(users, users, folder_bytes(target), model_name)


def table_step(run: RankingRun, view: PrerankRun, week: str) -> StepResult:
    """The week's table at the locked depth, one part per chunk (no label is read)."""
    depth = run.settings.v_tables.keep_depth
    sources = week_sources(view, week)
    folders = channel_folders(view, week)
    staged = stage_folder(view, TABLE)
    checks, rows = {R6: NO_ROWS, R5: NO_ROWS}, 0
    pair_chunk = view.settings.pair_chunk_size
    for chunk in range(len(folders[R6])):
        pairs = chunk_pairs(view.lock, folders, chunk, view.settings.measures.rrf_k)
        table = table_part(
            pairs, depth, lambda kept: table_rows(kept, sources, view.columns, pair_chunk)
        )
        checks = {R6: checks[R6] + dot_check(table, R6, "tt_dot"),
                  R5: checks[R5] + dot_check(table, R5, "wals_dot")}  # fmt: skip
        write_part(table, staged, chunk)
        rows += table.height
    detail = check_dots(week, checks, view.settings.dot_relative_tolerance, with_r5=True)
    target = view.paths.prerank_output_dir(week, TABLE)
    # Which vectors and models the four dot and pair scores came from (v2-s6-m3).
    made_from = table_sources(source_folders(view.candidates, view.paths, week))
    commit_folder(staged, target, {"fold": week, "rows": rows, "parts": len(folders[R6]),
                                   "keep_depth": depth, "dot_checks": detail,
                                   SOURCES: made_from, "run_id": run.run_id})  # fmt: skip
    return StepResult(rows, sources.queries.height, folder_bytes(target), detail)


def samples_step(run: RankingRun, view: PrerankRun, week: str) -> StepResult:
    """The pre-ranker's samples of the week by the lock's sampling (its labels read first)."""
    purpose = (RANK_CHECK_LABELS_PURPOSE if week in run.settings.f_weeks
               else RANK_PRERANK_LABELS_PURPOSE)  # fmt: skip
    answers = week_answers(run, week, (week, purpose))
    lock = read_lock_document(run)
    drawn = view.settings.sampling
    sampling = (drawn.seed, drawn.negatives_per_positive,
                int(lock["sampling"]["negatives_per_positive"]), int(lock["depth"]))  # fmt: skip
    folders = channel_folders(view, week)
    tables = part_files(verified_folder(view.paths.prerank_output_dir(week, TABLE)))
    staged = stage_folder(view, SAMPLES)
    rows = 0
    for chunk in range(len(folders[R6])):
        pairs = chunk_pairs(view.lock, folders, chunk, view.settings.measures.rrf_k)
        is_label = label_flags(pairs[QUERY_ID].to_numpy(), pairs["article_idx"].to_numpy(),
                               answers.labels)  # fmt: skip
        sample = sample_part(pairs, is_label, pl.read_parquet(tables[chunk]), sampling)
        check_frame(sample, view.columns.sample_schema(), "a part of the samples")
        write_part(sample, staged, chunk)
        rows += sample.height
    target = view.paths.prerank_output_dir(week, SAMPLES)
    commit_folder(staged, target, {"fold": week, "rows": rows, "run_id": run.run_id,
                                   "sampling": dict(zip(("seed", "drawn", "kept", "depth"),
                                                        sampling, strict=True))})  # fmt: skip
    return StepResult(rows, answers.labels.query_ids.size, folder_bytes(target), "")


def compare_output(
    run: RankingRun, view: PrerankRun, week: str, output: str
) -> list[dict[str, str]]:
    """The check rows of one output (table or samples) of the week against stage 3's."""
    depth = run.settings.v_tables.keep_depth
    negatives = int(read_lock_document(run)["sampling"]["negatives_per_positive"])
    mine = part_files(verified_folder(view.paths.prerank_output_dir(week, output)))
    theirs = part_files(verified_folder(run.prerank_paths.prerank_output_dir(week, output)))
    if len(mine) != len(theirs):
        raise ValueError(f"{week} {output}: {len(mine)} parts against stage 3's {len(theirs)}")
    keep = pl.col(DEPTH) <= depth if output == TABLE else row_filter(negatives, depth)
    checks: dict[str, ColumnCheck] = {}
    for path, other in zip(mine, theirs, strict=True):
        add_part(checks, pl.read_parquet(path), pl.read_parquet(other).filter(keep),
                 f"{week} {output} {path.name}")  # fmt: skip
    tables, sums = run.settings.v_tables, run.settings.float_sums
    allowed = allowances([(tables.recomputed_columns, tables.recomputed_relative_tolerance),
                          (sums.columns, sums.relative_tolerance)])  # fmt: skip
    return check_rows(week, output, checks, allowed)


def check_step(run: RankingRun, view: PrerankRun, week: str) -> StepResult:
    """The check of the V path on F4: check_{week}.csv, then a stop if a column fails."""
    rows = compare_output(run, view, week, TABLE) + compare_output(run, view, week, SAMPLES)
    write_new_table(part_table_file(view.paths, CHECK_TABLE, week), CHECK_COLUMNS, rows)
    wrong = failed(rows)
    if wrong:
        raise ValueError(f"the check of the V path on {week} fails on {wrong}: see "
                         f"check_{week}.csv; nothing is changed to make it pass")  # fmt: skip
    loose = [f"{row['output']}.{row['column']} {row['not_bit_equal']}" for row in rows
             if row["not_bit_equal"] != "0"]  # fmt: skip
    return StepResult(len(rows), 0, 0, f"every column passes; not bit-equal: {loose or 'none'}")


def step_is_done(run: RankingRun, view: PrerankRun, week: str, step: str) -> bool:
    """True if the step's output (its record, or its table) exists."""
    if step == CHECK_STEP:
        return part_table_file(view.paths, CHECK_TABLE, week).exists()
    folder: Path = view.paths.prerank_output_dir(week, step)
    return output_is_done(folder)


def run_step(run: RankingRun, week: str, step: str) -> None:
    """Run one step of the week unless its output exists, and record it.

    Raises:
        ValueError: If the step is not a step of the week.
    """
    steps = week_steps(run.settings, week)
    if step not in steps:
        raise ValueError(f"{step} is not a step of {week}: {steps}")
    view = prerank_view(run)
    if step_is_done(run, view, week, step):
        LOGGER.info("%s %s: done before, skipped", week, step)
        return
    started = time.perf_counter()
    if step == "r4_source":
        result = r4_source_step(view, week)
    elif step == "lookups":
        result = lookups_step(view, week)
    else:
        result = {
            "r12_vectors": r12_vectors_step,
            "table": table_step,
            "samples": samples_step,
            CHECK_STEP: check_step,
        }[step](run, view, week)
    seconds = time.perf_counter() - started
    row = generation_row(view, week, step, result, seconds)
    append_row(part_table_file(view.paths, GENERATION_TABLE, week), GENERATION_COLUMNS, row)
    LOGGER.info("%s %s: %d rows in %.1f s (%s)", week, step, result.rows, seconds, result.detail)
