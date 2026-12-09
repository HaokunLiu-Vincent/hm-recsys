"""A week's pre-ranking sources, table and samples by the stage-5 path (v2-s5-m0; torch, CPU).

docs/proposal.md §5.14. Stage 4's V path, through week_view (that week is its only V week, its
candidates the frozen ones of part C for V4 and m0's own for a T week), one step per process:

    r12_vectors  R12's vectors of the week from the chain model that predicts it: for V4 the
                 kept one (stage 4's chains/r12/V3/V3.pt), for a T week m0's own chain's
    r4_source    R4's seeds and kept neighbours (stage 3's step)
    lookups      the article, customer and affinity lookups (stage 3's step)
    table        the pre-ranking table at the locked depth (hmrec.ranking.week.table_step)
    samples      the pre-ranker's samples by the lock's sampling (stage 4's hmrec.ranking.vpath),
                 for V4 and T1-T3 only (T4's are never built), the labels from
                 hmrec.final_test.samples; recorded blind (no count of rows)

The rehearsal (part r-week, V4): every output against stage 4's of V4 (compare_rehearsal): the
R12 vectors, R4's source, the lookups, the table and the samples exactly, except the four float
sums (within the config's float_sums).

Torch side; no lightgbm.
"""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hmrec.csv_records import append_row
from hmrec.final_test import rehearsal
from hmrec.final_test.chains import located
from hmrec.final_test.context import FinalTestRun, frozen_view, week_view
from hmrec.final_test.records import CHECK_COLUMNS, CHECKS, check_row, write_rows
from hmrec.final_test.samples import answers_for_samples
from hmrec.frozen_candidates.models import load_r12_model, r12_config, r12_tables
from hmrec.frozen_candidates.steps import trained_week, week_model
from hmrec.frozen_candidates.week import v1_inputs
from hmrec.logging_utils import get_logger
from hmrec.preranking.columns import QUERY_ID, check_frame
from hmrec.preranking.context import R12_CHAIN, PrerankRun, r12_chain
from hmrec.preranking.samples import label_flags
from hmrec.preranking.sources import R12_VECTORS, stage_folder, week_queries
from hmrec.preranking.week import (
    GENERATION_COLUMNS,
    GENERATION_TABLE,
    R6,
    SAMPLES,
    TABLE,
    StepResult,
    channel_folders,
    chunk_pairs,
    folder_bytes,
    generation_row,
    lookups_step,
    r4_source_step,
    write_part,
)
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file, verified_folder
from hmrec.ranking.context import RankingRun, read_lock_document
from hmrec.ranking.vpath import sample_part
from hmrec.ranking.week import table_step
from hmrec.recall.build import twotower_chunks
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_v2.sequential.infer import load_sequence_vectors, save_sequence_vectors
from hmrec.recall_v2.sequential.infer import week_vectors as r12_week_vectors
from hmrec.union_search.parts import part_files

LOGGER = get_logger("final_test.week")
STEPS = ("r12_vectors", "r4_source", "lookups", TABLE, SAMPLES)
CPU = "cpu"


def week_steps_of(run: FinalTestRun, week: str) -> list[str]:
    """The steps of a week: every step, except the samples of a week no window holds (T4)."""
    with_samples = week in run.settings.weeks_with_samples()
    return [step for step in STEPS if step != SAMPLES or with_samples]


def r12_model(run: FinalTestRun, week: str) -> tuple[Path, str]:
    """The chain model that predicts the week: the kept one for V4, m0's own for a T week."""
    if run.is_rehearsal_week(week):
        file, sha256, _ = located(run, run.settings.chains["r12"].start)
        return file, sha256
    view = frozen_view(run, (week,), trained_week(run.manifest, week))
    return week_model(view, R12_CHAIN, week)


def r12_vectors_step(run: FinalTestRun, prerank: PrerankRun, week: str) -> StepResult:
    """R12's vectors of the week from the model that predicts it, on the CPU.

    Stage 4's step with the model named here.
    """
    file, sha256 = r12_model(run, week)
    view = replace(frozen_view(run, (week,), trained_week(run.manifest, week)), device=CPU)
    chain = r12_chain(run.m0.lock)
    config, tables = r12_config(view, chain), r12_tables(view)
    model = load_r12_model(view, config, tables, file, sha256)
    features = items_to_device(tables.items, torch.device(CPU))
    queries = week_queries(prerank, week)
    inputs = v1_inputs(view, run.manifest.get(week))
    with torch.no_grad():
        vectors = r12_week_vectors(model, features, queries, inputs,
                                   twotower_chunks(run.base).encode_queries)  # fmt: skip
    staged = stage_folder(prerank, R12_VECTORS)
    staged.rmdir()  # save_sequence_vectors makes the folder itself
    save_sequence_vectors(vectors, staged, week)
    users = int(vectors.user_vectors.shape[0])
    target = prerank.paths.prerank_output_dir(week, R12_VECTORS)
    name = f"{file.parent.name}/{file.name}"
    commit_folder(staged, target, {"fold": week, "model": name, "model_sha256": sha256,
                                   "users": users, "run_id": run.run_id})  # fmt: skip
    return StepResult(users, users, folder_bytes(target), name)


def samples_step(run: FinalTestRun, ranking: RankingRun, prerank: PrerankRun, week: str) -> (
    StepResult
):  # fmt: skip
    """The pre-ranker's samples of the week by the lock's sampling, recorded blind."""
    answers = answers_for_samples(run, ranking, week, week)
    lock = read_lock_document(ranking)
    drawn = prerank.settings.sampling
    sampling = (drawn.seed, drawn.negatives_per_positive,
                int(lock["sampling"]["negatives_per_positive"]), int(lock["depth"]))  # fmt: skip
    folders = channel_folders(prerank, week)
    tables = part_files(verified_folder(prerank.paths.prerank_output_dir(week, TABLE)))
    staged = stage_folder(prerank, SAMPLES)
    for chunk in range(len(folders[R6])):
        pairs = chunk_pairs(prerank.lock, folders, chunk, prerank.settings.measures.rrf_k)
        is_label = label_flags(pairs[QUERY_ID].to_numpy(), pairs["article_idx"].to_numpy(),
                               answers.labels)  # fmt: skip
        sample = sample_part(pairs, is_label, pl.read_parquet(tables[chunk]), sampling)
        check_frame(sample, prerank.columns.sample_schema(), "a part of the samples")
        write_part(sample, staged, chunk)
    target = prerank.paths.prerank_output_dir(week, SAMPLES)
    commit_folder(staged, target, {"fold": week, "run_id": run.run_id,
                                   "sampling": dict(zip(("seed", "drawn", "kept", "depth"),
                                                        sampling, strict=True))})  # fmt: skip
    # Blind: no count of the sample rows or of the labels.
    return StepResult(0, 0, folder_bytes(target), "blind")


def run_week_step(run: FinalTestRun, week: str, step: str) -> None:
    """One step of the week in THIS process, unless its output exists; then its row.

    Raises:
        ValueError: If the step is not a step of the week.
    """
    if step not in week_steps_of(run, week):
        raise ValueError(f"{step} is not a step of {week}: {week_steps_of(run, week)}")
    ranking, prerank = week_view(run, week)
    if output_is_done(prerank.paths.prerank_output_dir(week, step)):
        LOGGER.info("%s %s: done before, skipped", week, step)
        return
    torch.set_num_threads(run.base.num_threads)
    started = time.perf_counter()
    if step == "r12_vectors":
        result = r12_vectors_step(run, prerank, week)
    elif step == "r4_source":
        result = r4_source_step(prerank, week)
    elif step == "lookups":
        result = lookups_step(prerank, week)
    elif step == TABLE:
        result = table_step(ranking, prerank, week)
    else:
        result = samples_step(run, ranking, prerank, week)
    seconds = time.perf_counter() - started
    row = generation_row(prerank, week, step, result, seconds)
    append_row(part_table_file(prerank.paths, GENERATION_TABLE, week), GENERATION_COLUMNS, row)
    LOGGER.info("%s %s: %.1f s (%s)", week, step, seconds, result.detail)


# ---------------------------------------------------------------- the rehearsal's comparison


def compare_vector_folders(mine: Path, theirs: Path, week: str) -> None:
    """R12's vectors of two folders: every array equal.

    Raises:
        ValueError: If one differs.
    """
    a = load_sequence_vectors(verified_folder(mine), week)
    b = load_sequence_vectors(verified_folder(theirs), week)
    for field in ("user_customer_idx", "user_vectors", "item_article_idx", "item_vectors"):
        if not np.array_equal(getattr(a, field), getattr(b, field)):
            raise ValueError(f"r-week: R12's {field} differ from stage 4's")


def compare_files(mine: Path, theirs: Path) -> str:
    """Two committed folders of files, compared file by file.

    Every parquet file's frame equal, every other file's bytes equal (the record excluded).

    Raises:
        ValueError: If a file is missing or differs.
    """
    names = sorted(path.name for path in verified_folder(mine).iterdir() if path.is_file())
    other = sorted(path.name for path in verified_folder(theirs).iterdir() if path.is_file())
    if names != other:
        raise ValueError(f"{mine.name}: the files {names} differ from {other}")
    for name in names:
        if name.endswith(".parquet"):
            rehearsal.compare_frames(pl.read_parquet(mine / name), pl.read_parquet(theirs / name),
                                     (), 0.0)  # fmt: skip
        elif (mine / name).read_bytes() != (theirs / name).read_bytes():
            raise ValueError(f"{mine.name}/{name} differs from stage 4's")
    return f"{len(names)} files equal"


def compare_rehearsal(run: FinalTestRun, part: str) -> list[dict[str, str]]:
    """r-week: m0's V4 sources, table and samples against stage 4's (see the module docstring)."""
    week = run.settings.rehearsal_week
    rehearsal.require_rehearsal_week(run, week)
    mine, theirs = run.paths, run.state("ranking")
    sums = run.m0.settings.float_sums.columns
    tolerance = run.settings.tolerances.float_sums
    compare_vector_folders(mine.prerank_output_dir(week, R12_VECTORS),
                           theirs.prerank_output_dir(week, R12_VECTORS), week)  # fmt: skip
    checks = [check_row(part, week, R12_VECTORS, "every array equal")]
    for step in ("r4_source", "lookups"):
        detail = compare_files(mine.prerank_output_dir(week, step),
                               theirs.prerank_output_dir(week, step))  # fmt: skip
        checks.append(check_row(part, week, step, detail))
    for step in (TABLE, SAMPLES):
        detail = rehearsal.compare_folders(
            mine.prerank_output_dir(week, step),
            theirs.prerank_output_dir(week, step),
            sums,
            tolerance,
        )
        checks.append(check_row(part, week, step, detail))
    return checks


def finish_part(run: FinalTestRun, part: str) -> None:
    """After every step: the rehearsal's comparison (V4) or a check row of each T week's steps."""
    checks = []
    for week in run.settings.part(part).weeks:
        if run.is_rehearsal_week(week):
            checks += compare_rehearsal(run, part)
        else:
            _, prerank = week_view(run, week)
            for step in week_steps_of(run, week):
                verified_folder(prerank.paths.prerank_output_dir(week, step))
                checks.append(check_row(part, week, step, "committed and verified"))
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
