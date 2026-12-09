"""The DCNv2 arm of stage 5: C with seed 42 trained and scored for a target (v2-s5-m0; torch).

docs/proposal.md §5.14; configs/v2/rank.lock.yaml (dcnv2). For each target (the rehearsal's V4,
then T1-T4), the lock's DCNv2 arm (phase A's inputs, transform, model and loss; 3 epochs at the
learning rate 0.0005, the cosine over the 3 epochs; seed 42) is trained on its window's samples
on the T4 by phase B's code (hmrec.ranking.dcn_inputs, dcn_train, dcn_score): the window's
weeks are read where they are (an F or V week in stage 4's state, a T week in m0's own), copied
to the local disk and checked first. Then the target's panel is scored WITHOUT labels and the
last epoch's scores are kept (query_id, article_idx, score float32), with model.pt (phase B's
layout of it).

BLIND: a target whose window holds a T week records no training rows, batches or loss. A
non-finite training loss still stops the job (hmrec.ranking.dcn_train raises with no value).

The rehearsal (part r-dcn, V4): the scored keys must be lock-dcn's; the largest score
difference is reported. A training on a GPU is not bit-reproducible, so its sums are compared
in r-eval within the lock's 1e-5.

Torch side; no lightgbm.
"""

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hmrec.final_test import rehearsal
from hmrec.final_test.context import FinalTestRun, dcn_view, week_view
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    TIMING,
    TIMING_COLUMNS,
    blind_fields,
    check_row,
    folder_rows,
    write_rows,
)
from hmrec.gpu_compute.device import torch_device
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.search_job import LocalCopies, local_copies
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.context import RankingRun
from hmrec.ranking.dcn_inputs import Layout, layout_of, model_inputs, prepare_training
from hmrec.ranking.dcn_job import eval_model
from hmrec.ranking.dcn_order import queries_of
from hmrec.ranking.dcn_score import Scored, score_panel
from hmrec.ranking.dcn_train import ModelShape, Trained, train_seed
from hmrec.ranking.search_inputs import index_of
from hmrec.union_search.parts import part_files

LOGGER = get_logger("final_test.dcn")
MODEL, SCORES = "dcn_model", "dcn_scores"
MODEL_FILE = "model.pt"
WIDE, SAMPLES = "wide", "samples"


def lock_training(run: FinalTestRun) -> tuple[int, float, int, int]:
    """(epochs, learning rate, cross layers, seed) of the lock's DCNv2 arm.

    Raises:
        ValueError: If the lock's arm reads the item ID or the attention, or its seed is not the
            config's.
    """
    arm = run.lock["dcnv2"]
    training = arm["training"]
    if int(arm["seed"]) != run.settings.dcnv2_seed:
        raise ValueError(f"the lock's DCNv2 seed {arm['seed']} is not the config's")
    if arm["inputs"].get("item_id") or arm["inputs"].get("attention"):
        raise ValueError("the lock's DCNv2 arm reads no item ID and no attention")
    return (int(training["epochs"]), float(training["learning_rate"]),
            int(arm["model"]["cross_layers"]), int(arm["seed"]))  # fmt: skip


def local_pairs(run: FinalTestRun, week: str, copies: LocalCopies) -> list[tuple[Path, Path]]:
    """A training week's (wide part, sample part) pairs, copied from the state that holds them.

    Raises:
        ValueError: If the two folders hold another number of parts.
    """
    paths = run.ranking_week_paths(week)
    wide = part_files(copies.folder(paths.ranking_output_dir(week, WIDE)))
    samples = part_files(copies.folder(paths.ranking_output_dir(week, SAMPLES)))
    if len(wide) != len(samples):
        raise ValueError(f"{week}: {len(wide)} wide parts against {len(samples)} sample parts")
    return list(zip(wide, samples, strict=True))


def train(
    run: FinalTestRun, ranking: RankingRun, target: str, copies: LocalCopies
) -> tuple[Trained, ModelShape, Layout, tuple[np.ndarray, np.ndarray]]:
    """C seed 42 trained for the target on its window.

    Returns:
        The training, the model's shape, the layout and the training rows' moments.
    """
    view = dcn_view(run, ranking)
    phase_a = view.settings.phase_a
    epochs, rate, cross_layers, seed = lock_training(run)
    layout = layout_of(ranking, phase_a.inputs)
    window = run.settings.windows[target]
    index = index_of([(week, local_pairs(run, week, copies)) for week in window],
                     phase_a.inputs.negatives)  # fmt: skip
    training = prepare_training(index, layout, phase_a.inputs)
    shape = ModelShape(int(layout.values.size), layout.cardinalities, phase_a.inputs.embedding_dim,
                       replace(phase_a.model, cross_layers=cross_layers))  # fmt: skip
    settings = replace(phase_a.training, epochs=epochs, learning_rate=rate)
    device = torch.device(run.runtime.device)
    trained = train_seed((training.prepared, queries_of(training.query_ids)), shape, settings,
                         (seed, epochs, device))  # fmt: skip
    return trained, shape, layout, training.moments


def save_model(folder: Path, trained: Trained, shape_layout: tuple[ModelShape, Layout],
               moments: tuple[np.ndarray, np.ndarray], seed: int) -> None:  # fmt: skip
    """model.pt: the last epoch's weights, the moments and the layout (phase B's layout)."""
    _, layout = shape_layout
    means, scales = moments
    torch.save({
        "state_dict": trained.snapshots[-1], "seed": seed,
        "means": torch.from_numpy(means), "scales": torch.from_numpy(scales),
        "features": list(layout.features.raw), "values": torch.from_numpy(layout.values),
        "categories": torch.from_numpy(layout.categories),
        "cardinalities": list(layout.cardinalities),
    }, folder / MODEL_FILE)  # fmt: skip


def commit_target(run: FinalTestRun, ranking: RankingRun, target: str) -> dict[str, Any]:
    """Train, keep the model, score and keep the scores (committed once); the two folders."""
    model_folder = run.paths.final_test_dir(MODEL, target)
    scores_folder = run.paths.final_test_dir(SCORES, target)
    if output_is_done(model_folder) and output_is_done(scores_folder):
        return {"model": verified_folder(model_folder), "scores": verified_folder(scores_folder)}
    phase_a = dcn_view(run, ranking).settings.phase_a
    staging = run.paths.final_test_staging_dir(run.run_id) / target
    device = torch.device(run.runtime.device)
    started = time.perf_counter()
    with local_copies() as copies:
        trained, shape, layout, moments = train(run, ranking, target, copies)
        trained_seconds = time.perf_counter() - started
        keep = staging / SCORES
        keep.mkdir(parents=True, exist_ok=False)
        scored = [Scored(run.settings.dcnv2_seed, len(trained.snapshots),
                         eval_model(shape, trained.snapshots[-1], device), keep)]  # fmt: skip
        parts = part_files(copies.folder(ranking.paths.ranking_output_dir(target, WIDE)))
        transform = model_inputs(layout, moments, phase_a.inputs.clip)
        measure = phase_a.measure
        score_panel(parts, scored, (layout.features, transform, device, measure.score_batch_rows,
                                    measure.k), None)  # fmt: skip
    (staging / MODEL).mkdir(parents=True, exist_ok=False)
    save_model(staging / MODEL, trained, (shape, layout), moments, run.settings.dcnv2_seed)
    blind = any(run.manifest.get(week).phase == "T" for week in run.settings.windows[target])
    fields = blind_fields({"target": target, "window": list(run.settings.windows[target]),
                           "epochs": len(trained.snapshots), "seed": run.settings.dcnv2_seed,
                           "train_seconds": trained_seconds,
                           "gpu_peak_gb": trained.gpu_peak_gb,
                           "run_id": run.run_id}, blind)  # fmt: skip
    commit_folder(staging / MODEL, model_folder, dict(fields))
    model_sha = str(output_record(verified_folder(model_folder))["files"][MODEL_FILE])
    commit_folder(keep, scores_folder, {"target": target, "model_sha256": model_sha,
                                        "run_id": run.run_id})  # fmt: skip
    return {"model": verified_folder(model_folder), "scores": verified_folder(scores_folder)}


def run_dcn_part(run: FinalTestRun, part: str) -> None:
    """One DCNv2 part: r-dcn (V4, with the rehearsal's check) or dcn-T1 ... dcn-T4."""
    torch_device(run.runtime)
    torch.set_num_threads(run.base.num_threads)
    files, checks, timing = [], [], []
    for week in run.settings.part(part).weeks:
        ranking, _ = week_view(run, week)
        started = time.perf_counter()
        out = commit_target(run, ranking, week)
        seconds = time.perf_counter() - started
        files += folder_rows(part, MODEL, week, out["model"], run.paths.state_root)
        files += folder_rows(part, SCORES, week, out["scores"], run.paths.state_root)
        if run.is_rehearsal_week(week):
            checks += rehearsal.check_dcn(run, part, out["scores"])
        else:
            checks.append(check_row(part, week, "trained", "C, seed 42, 3 epochs, scored"))
        timing.append({"part": part, "week": week, "step": "dcn", "seconds": repr(seconds),
                       "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
                       "machine_type": run.runtime.machine_type,
                       "num_threads": str(run.base.num_threads),
                       "git_commit": run.stamp.git_commit})  # fmt: skip
        LOGGER.info("%s: %s trained and scored in %.1f s", part, week, seconds)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
    write_rows(run.results, TIMING, part, TIMING_COLUMNS, timing)
