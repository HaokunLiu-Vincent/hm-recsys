"""K's DCNv2 arm (C, seed 42) and its scores of a shard, then the shard's Top-12 (v2-s5-m2; torch).

docs/proposal.md §5.15; configs/v2/rank.lock.yaml (dcnv2).

    dcn-K       C trained once for K on the T4 by m0's training (phase B's code: 3 epochs at the
                rate 0.0005, seed 42), its rows each week's (wide part, sample part) pairs, where
                T4's wide table is m0's and T4's samples are m2's (hmrec.kaggle.train_lgb's
                pairs_of, read through local copies here); model.pt in m0's layout
    dcn-Kxx     a shard's panel scored by K's C (r-dcn-R0x: by m0's C of T4, nothing trained),
                WITHOUT labels, kept as final_test/dcn_scores/{shard}/; then the shard's blend
                and Top-12 by m0's write_week (hmrec.final_test.predictions, plain)

K's training losses are recorded (T4's labels are training labels now).

Torch side; no lightgbm.
"""

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hmrec.final_test.context import dcn_view, week_view
from hmrec.final_test.dcn import MODEL, MODEL_FILE, SCORES, lock_training, save_model
from hmrec.final_test.predictions import write_week
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    check_row,
    file_sha256,
    folder_rows,
    write_rows,
)
from hmrec.gpu_compute.device import torch_device
from hmrec.kaggle.context import TEST, KaggleRun, KaggleView
from hmrec.logging_utils import get_logger
from hmrec.preranking.search_job import LocalCopies, local_copies
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder
from hmrec.ranking.context import RankingRun
from hmrec.ranking.dcn_inputs import Layout, layout_of, model_inputs, prepare_training
from hmrec.ranking.dcn_job import eval_model
from hmrec.ranking.dcn_order import queries_of
from hmrec.ranking.dcn_score import Scored, score_panel
from hmrec.ranking.dcn_train import ModelShape, Trained, train_seed
from hmrec.ranking.search_inputs import Features, index_of
from hmrec.union_search.parts import part_files

LOGGER = get_logger("kaggle.dcn")
WIDE, SAMPLES = "wide", "samples"


def local_pairs(view: KaggleView, week: str, copies: LocalCopies) -> list[tuple[Path, Path]]:
    """A training week's (wide part, sample part) pairs, copied to the local disk.

    The wide table is read from m0's state, the samples from m0's (T1-T3) or m2's (T4).

    Raises:
        ValueError: If the two folders hold another number of parts.
    """
    wide = part_files(copies.folder(view.state(TEST).ranking_output_dir(week, WIDE)))
    root = view.paths if view.own_training_week(week) else view.state(TEST)
    samples = part_files(copies.folder(root.ranking_output_dir(week, SAMPLES)))
    if len(wide) != len(samples):
        raise ValueError(f"{week}: {len(wide)} wide parts against {len(samples)} sample parts")
    return list(zip(wide, samples, strict=True))


def train_c(
    view: KaggleView, ranking: RankingRun, copies: LocalCopies
) -> tuple[Trained, ModelShape, Layout, tuple[np.ndarray, np.ndarray], int]:
    """C seed 42 trained for K on T1-T4 (m0's training, with local_pairs).

    Returns:
        The training, the model's shape, the layout, the training rows' moments and the rows.
    """
    phase_a = dcn_view(view, ranking).settings.phase_a
    epochs, rate, cross_layers, seed = lock_training(view)
    layout = layout_of(ranking, phase_a.inputs)
    index = index_of(
        [(week, local_pairs(view, week, copies)) for week in view.window], phase_a.inputs.negatives
    )
    training = prepare_training(index, layout, phase_a.inputs)
    shape = ModelShape(
        int(layout.values.size),
        layout.cardinalities,
        phase_a.inputs.embedding_dim,
        replace(phase_a.model, cross_layers=cross_layers),
    )
    settings = replace(phase_a.training, epochs=epochs, learning_rate=rate)
    device = torch.device(view.runtime.device)
    trained = train_seed(
        (training.prepared, queries_of(training.query_ids)), shape, settings, (seed, epochs, device)
    )
    return trained, shape, layout, training.moments, int(index.labels.size)


def run_dcn_k(run: KaggleRun, part: str) -> None:
    """dcn-K: C of K trained on T1-T4 and kept (committed once)."""
    torch_device(run.base.runtime)
    torch.set_num_threads(run.base.base.num_threads)
    view = run.k_view()
    k = run.settings.week.name
    folder = view.paths.final_test_dir(MODEL, k)
    if not output_is_done(folder):
        ranking, _ = week_view(view, k)
        started = time.perf_counter()
        with local_copies() as copies:
            trained, shape, layout, moments, rows = train_c(view, ranking, copies)
        staging = view.paths.final_test_staging_dir(view.run_id) / k / MODEL
        staging.mkdir(parents=True, exist_ok=False)
        save_model(staging, trained, (shape, layout), moments, view.settings.dcnv2_seed)
        commit_folder(
            staging,
            folder,
            {
                "target": k,
                "window": list(view.window),
                "epochs": len(trained.snapshots),
                "seed": view.settings.dcnv2_seed,
                "rows": rows,
                "losses": list(trained.losses),
                "batches": trained.batches,
                "train_seconds": time.perf_counter() - started,
                "gpu_peak_gb": trained.gpu_peak_gb,
                "run_id": view.run_id,
            },
        )
        LOGGER.info("%s: C trained on %d rows, epoch losses %s", part, rows, trained.losses)
    folder = verified_folder(folder)
    write_rows(
        run.results,
        FILES,
        part,
        FILE_COLUMNS,
        folder_rows(part, MODEL, k, folder, view.paths.state_root),
    )
    write_rows(
        run.results,
        CHECKS,
        part,
        CHECK_COLUMNS,
        [check_row(part, k, "trained", "C, seed 42, 3 epochs at 0.0005, on T1-T4")],
    )


def saved_model(view: KaggleView, folder: Path) -> tuple[dict[str, Any], Layout, ModelShape]:
    """A kept model.pt of m0's layout: its payload, its layout and its shape.

    Raises:
        ValueError: If its columns are not the lock's arm's.
    """
    payload = torch.load(folder / MODEL_FILE, map_location="cpu", weights_only=True)
    phase_a = view.phase_b.phase_a
    columns = view.m0.columns.of_groups(phase_a.inputs.groups)
    if tuple(payload["features"]) != tuple(columns):
        raise ValueError(f"{folder.name}: the model's columns are not the lock's arm's")
    layout = Layout(
        Features(tuple(payload["features"]), (), ""),
        payload["values"].numpy(),
        payload["categories"].numpy(),
        tuple(payload["cardinalities"]),
    )
    _, _, cross_layers, _ = lock_training(view)
    shape = ModelShape(
        int(layout.values.size),
        layout.cardinalities,
        phase_a.inputs.embedding_dim,
        replace(phase_a.model, cross_layers=cross_layers),
    )
    return payload, layout, shape


def score_shard(run: KaggleRun, shard: str) -> Path:
    """The shard's panel scored by its C, kept (committed once); the folder."""
    view = run.shard_view(shard)
    target = view.paths.final_test_dir(SCORES, shard)
    if output_is_done(target):
        return verified_folder(target)
    folder = verified_folder(run.models(shard).dcn)
    payload, layout, shape = saved_model(view, folder)
    device = torch.device(view.runtime.device)
    model = eval_model(shape, payload["state_dict"], device)
    staging = view.paths.final_test_staging_dir(view.run_id) / shard / SCORES
    staging.mkdir(parents=True, exist_ok=False)
    epochs, _, _, _ = lock_training(view)
    scored = [Scored(int(payload["seed"]), epochs, model, staging)]
    phase_a = view.phase_b.phase_a
    inputs = model_inputs(
        layout, (payload["means"].numpy(), payload["scales"].numpy()), phase_a.inputs.clip
    )
    started = time.perf_counter()
    with local_copies() as copies:
        parts = part_files(copies.folder(view.paths.ranking_output_dir(shard, WIDE)))
        score_panel(
            parts,
            scored,
            (layout.features, inputs, device, phase_a.measure.score_batch_rows, phase_a.measure.k),
            None,
        )
    commit_folder(
        staging,
        target,
        {
            "target": shard,
            "model_sha256": file_sha256(folder / MODEL_FILE),
            "seconds": time.perf_counter() - started,
            "run_id": view.run_id,
        },
    )
    return verified_folder(target)


def run_dcn_shard(run: KaggleRun, part: str, shard: str) -> None:
    """r-dcn-R0x or dcn-Kxx: the shard's DCNv2 scores, then its blend and Top-12s."""
    torch_device(run.base.runtime)
    torch.set_num_threads(run.base.base.num_threads)
    scores = score_shard(run, shard)
    folders = write_week(run.shard_view(shard), shard)
    view = run.shard_view(shard)
    files = folder_rows(part, SCORES, shard, scores, view.paths.state_root)
    for order, folder in folders.items():
        files += folder_rows(part, f"top12-{order}", shard, folder, view.paths.state_root)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(
        run.results,
        CHECKS,
        part,
        CHECK_COLUMNS,
        [
            check_row(
                part, shard, "scored", "C's scores of the panel; the blend and the Top-12s written"
            )
        ],
    )
