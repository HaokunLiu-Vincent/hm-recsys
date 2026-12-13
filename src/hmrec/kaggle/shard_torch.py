"""A shard's torch-side steps: its candidates, its pre-ranking table, its wide table (v2-s5-m2).

docs/proposal.md §5.15. A shard is a week of its own for m0's code (hmrec.kaggle.context): every
step is part C's, stage 3's or stage 4's code, unchanged, through m0's views on m2's state. Only
the models are named here, because a shard's week is not the week its models predict (K's models
predict K; the rehearsal's models of m0 predict T4):

    candidates   R6's vectors from the shard's R6 model (m0's step for a kept model,
                 hmrec.final_test.candidates.kept_r6_vectors), then the six channels of the
                 recall lock by part C's step (R5 reads the shard's rows of its fit, written by
                 the base part with the query list)
    week         R12's vectors from the shard's R12 model (stage 4's step with the model named),
                 R4's source, the lookups and the pre-ranking table at depth 800 by stage 3's and
                 stage 4's steps; no samples (no label)
    wide         stage 4's wide table of the shard's panel (hmrec.ranking.wide.run_wide)

Each step runs in its own process (scripts/v2_kaggle.py --one) and is skipped if its output is
committed. No label is read.

Torch side; no lightgbm.
"""

import time
from dataclasses import replace
from pathlib import Path

import torch

from hmrec.csv_records import append_row
from hmrec.final_test.candidates import candidates_view, kept_r6_vectors
from hmrec.final_test.chains import located
from hmrec.final_test.context import frozen_view, week_view
from hmrec.frozen_candidates.models import load_r12_model, r12_config, r12_tables
from hmrec.frozen_candidates.steps import R6_VECTORS_STEP, trained_week
from hmrec.frozen_candidates.week import (
    generation_row,
    record_step,
    require_week,
    run_week_step,
    step_is_done,
    v1_inputs,
)
from hmrec.kaggle.context import KaggleRun, KaggleView
from hmrec.kaggle.plan import WEEK_STEPS, candidate_steps
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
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
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file
from hmrec.ranking.week import table_step
from hmrec.ranking.wide import run_wide
from hmrec.recall.build import twotower_chunks
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_v2.sequential.infer import save_sequence_vectors
from hmrec.recall_v2.sequential.infer import week_vectors as r12_week_vectors

LOGGER = get_logger("kaggle.shard_torch")
WIDE_STEP = "wide"
CPU = "cpu"


def r6_vectors_step(run: KaggleRun, shard: str) -> None:
    """R6's vectors of the shard from its R6 model, recorded as part C records a step."""
    view = candidates_view(run.shard_view(shard), shard)
    require_week(view, shard)
    if step_is_done(view, shard, R6_VECTORS_STEP):
        LOGGER.info("%s %s: recorded by an earlier run; skipped", shard, R6_VECTORS_STEP)
        return
    torch.set_num_threads(view.base.num_threads)
    file, sha256, _ = located(run.shard_view(shard), run.models(shard).r6)
    staged = view.paths.search_staging_dir(view.run_id) / shard / R6_VECTORS_STEP
    staged.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    output = kept_r6_vectors(view, shard, staged, (file, sha256))
    peak = read_process_peak_memory().process_max_rss_gb
    row = generation_row(
        view, shard, R6_VECTORS_STEP, output, (time.perf_counter() - started, peak)
    )
    record_step(view, shard, R6_VECTORS_STEP, row, output.output)


def run_candidate_step(run: KaggleRun, shard: str, step: str) -> None:
    """One step of a shard's candidates in THIS process.

    Raises:
        ValueError: If the step is not one of the shard's candidate steps.
    """
    if step not in candidate_steps(run):
        raise ValueError(f"{step} is not a candidate step of {shard}")
    if step == R6_VECTORS_STEP:
        r6_vectors_step(run, shard)
        return
    run_week_step(candidates_view(run.shard_view(shard), shard), shard, step)


def r12_vectors_step(
    view: KaggleView, prerank: PrerankRun, shard: str, model: tuple[Path, str]
) -> StepResult:
    """R12's vectors of the shard from the model named, on the CPU (stage 4's step).

    Args:
        view: The shard's view.
        prerank: Stage 3's context of the shard (m0's week_view).
        shard: The shard.
        model: (the model file, its sha256).
    """
    file, sha256 = model
    previous = trained_week(view.manifest, shard)
    frozen = replace(frozen_view(view, (shard,), previous), device=CPU)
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
    commit_folder(
        staged,
        target,
        {
            "fold": shard,
            "model": name,
            "model_sha256": sha256,
            "users": users,
            "run_id": view.run_id,
        },
    )
    return StepResult(users, users, folder_bytes(target), name)


def run_table_step(run: KaggleRun, shard: str, step: str) -> None:
    """One step of the shard's pre-ranking sources and table in THIS process.

    Raises:
        ValueError: If the step is not one of WEEK_STEPS.
    """
    if step not in WEEK_STEPS:
        raise ValueError(f"{step} is not a step of {shard}'s table: {WEEK_STEPS}")
    view = run.shard_view(shard)
    ranking, prerank = week_view(view, shard)
    if output_is_done(prerank.paths.prerank_output_dir(shard, step)):
        LOGGER.info("%s %s: done before, skipped", shard, step)
        return
    torch.set_num_threads(view.base.num_threads)
    started = time.perf_counter()
    if step == "r12_vectors":
        file, sha256, _ = located(view, run.models(shard).r12)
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


def run_wide_step(run: KaggleRun, shard: str) -> None:
    """The shard's wide table (stage 4's run_wide; skipped by it if committed)."""
    torch.set_num_threads(run.base.base.num_threads)
    ranking, _ = week_view(run.shard_view(shard), shard)
    run_wide(ranking, shard)
