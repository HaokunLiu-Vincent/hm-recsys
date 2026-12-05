"""The feature sources of v2-s3-m0 (docs/proposal.md §5.7, item 1; torch side, on the CPU).

    R6    the vectors of the lock's chain: the D weeks' in the stage-2 state
          (search/{D}/r6v2_vectors), the F weeks' in the candidates' state
          (search/{F}/r6v2_vectors). Nothing is computed again.
    R5    the factors: the F weeks' are kept in the candidates' state (search/{F}/r5_factors);
          the D weeks' are fitted again here with v1's locked configuration, as part C fitted
          the F weeks (hmrec.frozen_candidates.week.r5_factors_step's code path), and kept in
          prerank/{D}/r5_factors/. r5_compare reports how the new fit differs from the D
          week's R5 candidates (their stored scores and their lists at the locked quota).
    R4    the week's seeds and kept neighbours (hmrec.preranking.r4_source), from the history
          before the anchor with v1's locked R4 configuration: prerank/{week}/r4_source/.
    R12   the kept chain (the lock's not_candidates) continued from the model that predicts D4
          with its selected update over D4, F1, F2, F3 on the T4 (continue_r12_chain, part C's
          code: hmrec.frozen_candidates.chains), and the F weeks' vectors from the model that
          predicts each (prerank/{F}/r12_vectors/, on the CPU as part C computed vectors). The D
          weeks' vectors are in the stage-2 state (search/{D}/r12_vectors).
    R11   the selected statistic per article (hmrec.preranking.lookups).

This module reads no label set; R12's updates read the purchases of their week (each read
recorded first by part C's code).
"""

from pathlib import Path

import numpy as np
import polars as pl
import torch

from hmrec.frozen_candidates.chains import continue_r12
from hmrec.frozen_candidates.models import load_r12_model, r12_config, r12_tables
from hmrec.frozen_candidates.steps import week_model
from hmrec.frozen_candidates.week import v1_channel, v1_inputs, vector_batches
from hmrec.gpu_compute.device import torch_device
from hmrec.locks import check_file_sha256
from hmrec.preranking.context import PrerankRun, frozen_view, r12_chain
from hmrec.preranking.r4_source import NEIGHBORS_FILE, R4, SEEDS_FILE, r4_tables
from hmrec.r6_search.records import commit_folder, verified_folder
from hmrec.recall.base import ARTICLE_IDX, QUERY_ID, RANK, SCORE
from hmrec.recall.build import build_statistical_channel, twotower_chunks
from hmrec.recall.locked import load_locked_recall
from hmrec.recall.r4_itemcf import ItemCFChannel
from hmrec.recall.r5_wals import WalsChannel
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_v2.sequential.infer import load_sequence_vectors, save_sequence_vectors
from hmrec.recall_v2.sequential.infer import week_vectors as r12_week_vectors
from hmrec.union_search.parts import part_files
from hmrec.vectors import UserItemVectors, dot_pairs, load_vectors, save_vectors

R5, R6 = "r5_wals", "r6_twotower"
TWOTOWER_SOURCE, WALS_SOURCE = "twotower", "wals"
R5_FACTORS, R12_VECTORS, R4_SOURCE = "r5_factors", "r12_vectors", "r4_source"
CPU = "cpu"


def week_queries(run: PrerankRun, week: str) -> pl.DataFrame:
    """The week's query list of the candidates' state (checked by its record), sorted."""
    return read_week_queries(run.candidates, week).sort(QUERY_ID)


def stage_folder(run: PrerankRun, name: str) -> Path:
    """A new, empty staging folder of the run for one output."""
    folder = run.paths.prerank_staging_dir(run.run_id) / name
    folder.mkdir(parents=True, exist_ok=False)
    return folder


# ---------------------------------------------------------------- R5


def fit_r5(run: PrerankRun, week: str) -> tuple[Path, dict[str, object]]:
    """Fit R5 on the D week with v1's locked configuration and commit its factors.

    The customers kept are the week's queries (the only ones the table scores), as part C did.

    Returns:
        (the committed folder, its record fields).
    """
    view = frozen_view(run)
    recall = v1_channel(view, R5)
    if not isinstance(recall, WalsChannel):
        raise TypeError(f"{R5} must build a WalsChannel, got {type(recall).__name__}")
    vectors = recall.fit(v1_inputs(view, run.manifest.get(week)))
    customers = week_queries(run, week)["customer_idx"].to_numpy()
    staged = stage_folder(run, R5_FACTORS)
    staged.rmdir()  # save_vectors makes the folder itself
    save_vectors(vectors, staged, WALS_SOURCE, week, customers, overwrite=False)
    kept = load_vectors(staged, WALS_SOURCE, week)
    fields: dict[str, object] = {
        "fold": week, "users": int(kept.user_vectors.shape[0]),
        "items": int(kept.item_vectors.shape[0]), "run_id": run.run_id,
        "lock_sha256": run.lock.entries[R5]["lock_sha256"],
    }  # fmt: skip
    target = run.paths.prerank_output_dir(week, R5_FACTORS)
    commit_folder(staged, target, fields)
    return target, fields


def r5_factors(run: PrerankRun, week: str) -> UserItemVectors:
    """The week's R5 factors: the new fit of a D week, the kept fit of an F week (checked)."""
    if run.settings.is_d_week(week):
        folder = run.paths.prerank_output_dir(week, R5_FACTORS)
    else:
        folder = run.candidates.search_week_dir(week) / R5_FACTORS
    return load_vectors(verified_folder(folder), WALS_SOURCE, week)


def stored_rows(run: PrerankRun, week: str, channel: str) -> pl.DataFrame:
    """A channel's frozen rows of the week (folder checked): query_id, article_idx, rank, score."""
    folder = verified_folder(run.candidates.search_week_dir(week) / channel)
    columns = [QUERY_ID, ARTICLE_IDX, RANK, SCORE]
    return pl.concat([pl.read_parquet(part, columns=columns) for part in part_files(folder)])


def list_differences(stored: pl.DataFrame, new: pl.DataFrame) -> tuple[int, int, int]:
    """(queries whose list differs, pairs of the stored lists, pairs in both lists).

    A list differs if its (article_idx, rank) pairs differ in any way.
    """
    keys = [QUERY_ID, ARTICLE_IDX, RANK]
    both = stored.select(keys).join(new.select(keys), on=keys, how="inner")
    same = (
        stored.group_by(QUERY_ID)
        .len()
        .join(both.group_by(QUERY_ID).len().rename({"len": "same"}), on=QUERY_ID, how="left")
    )
    new_sizes = new.group_by(QUERY_ID).len().rename({"len": "new"})
    same = same.join(new_sizes, on=QUERY_ID, how="full", coalesce=True).fill_null(0)
    differing = same.filter((pl.col("len") != pl.col("same")) | (pl.col("new") != pl.col("same")))
    shared = stored.select(QUERY_ID, ARTICLE_IDX).join(
        new.select(QUERY_ID, ARTICLE_IDX), on=[QUERY_ID, ARTICLE_IDX], how="inner"
    )
    return differing.height, stored.height, shared.height


def r5_compare(run: PrerankRun, week: str) -> dict[str, str]:
    """How the D week's new R5 fit differs from its frozen R5 candidates (no label is read).

    Returns:
        One row of r5_refit_{week}.csv: the stored rows, those whose stored score differs from
        the new factors' dot, the largest difference, the queries, those whose list at the
        locked quota differs, and the share of the stored pairs the new lists keep.
    """
    view = frozen_view(run)
    factors = r5_factors(run, week)
    stored = stored_rows(run, week, R5)
    queries = week_queries(run, week)
    customers = stored.join(queries, on=QUERY_ID, how="left")["customer_idx"].to_numpy()
    dots = dot_pairs(
        factors, customers, stored[ARTICLE_IDX].to_numpy(), run.settings.pair_chunk_size
    )
    scores = stored[SCORE].to_numpy()
    difference = np.abs(dots.astype(np.float64) - scores) / np.maximum(1.0, np.abs(scores))
    pool = v1_inputs(view, run.manifest.get(week)).active_pool
    new = pl.concat(list(vector_batches(view, queries, (factors, pool), R5)))
    differing, stored_pairs, shared = list_differences(stored, new)
    return {
        "week": week, "stored_rows": str(stored.height),
        "rows_score_differs": str(int(np.count_nonzero(dots != scores))),
        "max_score_difference": repr(float(np.nanmax(difference, initial=0.0))),
        "queries": str(queries.height), "queries_list_differs": str(differing),
        "stored_pairs": str(stored_pairs), "shared_pairs": str(shared),
        "new_rows": str(new.height), "quota": str(run.lock.quotas[R5]),
    }  # fmt: skip


# ---------------------------------------------------------------- R4


def r4_channel(run: PrerankRun) -> ItemCFChannel:
    """R4 with v1's locked configuration (the lock's not_candidates entry, its sha256 checked)."""
    entry = (run.lock.not_candidates or {})[R4]
    check_file_sha256(run.paths.project_root / entry["lock_file"], entry["lock_sha256"])
    raw = load_locked_recall(run.paths).channel(R4).config
    channel = build_statistical_channel(R4, raw, run.base)
    if not isinstance(channel, ItemCFChannel):
        raise TypeError(f"{R4} must build an ItemCFChannel, got {type(channel).__name__}")
    return channel


def build_r4_source(run: PrerankRun, week: str) -> tuple[Path, dict[str, object]]:
    """The week's R4 seeds and kept neighbours, committed to prerank/{week}/r4_source/."""
    channel = r4_channel(run)
    inputs = v1_inputs(frozen_view(run), run.manifest.get(week))
    seeds, neighbors, n_articles = r4_tables(channel, week_queries(run, week), inputs)
    staged = stage_folder(run, R4_SOURCE)
    seeds.write_parquet(staged / SEEDS_FILE)
    neighbors.write_parquet(staged / NEIGHBORS_FILE)
    fields: dict[str, object] = {
        "fold": week, "seeds": seeds.height, "neighbors": neighbors.height,
        "n_articles": n_articles, "alpha": channel.config.alpha, "run_id": run.run_id,
    }  # fmt: skip
    target = run.paths.prerank_output_dir(week, R4_SOURCE)
    commit_folder(staged, target, fields)
    return target, fields


# ---------------------------------------------------------------- R12


def continue_r12_chain(run: PrerankRun) -> None:
    """R12's kept chain over D4, F1, F2, F3 on the job's device (part C's code, stage 3's state)."""
    view = frozen_view(run)
    torch_device(run.runtime)
    torch.set_num_threads(run.base.num_threads)
    continue_r12(view, r12_chain(run.lock))


def build_r12_vectors(run: PrerankRun, week: str) -> tuple[Path, dict[str, object]]:
    """R12's vectors of an F week from the chain model that predicts it (on the CPU)."""
    view = frozen_view(run)
    chain = r12_chain(run.lock)
    file, sha256 = week_model(view, "r12", week)
    config = r12_config(view, chain)
    tables = r12_tables(view)
    model = load_r12_model(view, config, tables, file, sha256)
    features = items_to_device(tables.items, torch.device(CPU))
    queries = week_queries(run, week)
    chunk = twotower_chunks(run.base).encode_queries
    with torch.no_grad():
        inputs = v1_inputs(view, run.manifest.get(week))
        vectors = r12_week_vectors(model, features, queries, inputs, chunk)
    staged = stage_folder(run, R12_VECTORS)
    staged.rmdir()  # save_sequence_vectors makes the folder itself
    save_sequence_vectors(vectors, staged, week)
    fields: dict[str, object] = {
        "fold": week, "model": f"{file.parent.name}/{file.name}", "model_sha256": sha256,
        "users": int(vectors.user_vectors.shape[0]), "run_id": run.run_id,
    }  # fmt: skip
    target = run.paths.prerank_output_dir(week, R12_VECTORS)
    commit_folder(staged, target, fields)
    return target, fields


def r6_vectors(run: PrerankRun, week: str) -> UserItemVectors:
    """v2's R6 chain vectors of the week (stage-2 state for D, candidates' state for F)."""
    state = run.stage2 if run.settings.is_d_week(week) else run.candidates
    folder = verified_folder(state.search_week_dir(week) / "r6v2_vectors")
    return load_vectors(folder, TWOTOWER_SOURCE, week)


def r12_vectors(run: PrerankRun, week: str) -> UserItemVectors:
    """R12's chain vectors of the week (stage-2 state for D, this milestone's for F)."""
    if run.settings.is_d_week(week):
        folder = run.stage2.search_week_dir(week) / R12_VECTORS
    else:
        folder = run.paths.prerank_output_dir(week, R12_VECTORS)
    return load_sequence_vectors(verified_folder(folder), week)
