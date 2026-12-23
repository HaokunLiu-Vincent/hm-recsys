"""The tick's steps on the torch side (docs/mlops_v2.md §4.2).

The chains, o5-shard's candidates, week and wide steps, o4-dcn and o6-dcn. Each calls the
functions of stages 2-5 on the tick's view;
nothing is computed by new code, and every output is committed once by their code.

    c4-chain-*   the state's first tick: the bootstrap's checkpoint that predicts the tick's week,
                 copied into the work state at chains/<chain>/<week>/ with its record, each file
                 checked by sha256 (no update). A later tick: one locked update on the closed week
                 from the previous release's checkpoint (hmrec.final_test.chains.run_t_chain). Every
                 checkpoint a step opens must name the week the tick expects of it
                 (hmrec.tick_v2.chain_weeks, v2-s6-m5)
    candidates   one step of part C's week (hmrec.final_test.candidates.run_candidate_step); the
                 query list and R5's fit of a buyers-mode rehearsal are in place before (o1-base),
                 so those two steps skip
    week         one step of stage 4's V path (hmrec.final_test.week.run_week_step)
    wide         the shard's wide table (hmrec.ranking.wide.run_wide)
    o4-dcn       C (seed 42, 3 epochs at 0.0005) trained on the window and kept (model.pt), as
                 v2-s5-m2 trained K's C: the panel does not exist yet
    o6-dcn       the shard's panel scored by o4's C loaded from model.pt, as v2-s5-m2 scored a
                 shard; then the five Top-12 of the shard (hmrec.final_test.predictions.write_week)

This module loads torch and never lightgbm (AGENTS.md §5).
"""

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hmrec.final_test.candidates import run_candidate_step
from hmrec.final_test.chains import located, run_t_chain
from hmrec.final_test.context import FinalTestRun, dcn_view, week_view
from hmrec.final_test.dcn import MODEL, MODEL_FILE, SCORES, lock_training, save_model
from hmrec.final_test.predictions import write_week
from hmrec.final_test.records import blind_fields
from hmrec.final_test.week import run_week_step
from hmrec.frozen_candidates.steps import R6_VECTORS_STEP
from hmrec.gpu_compute.device import torch_device
from hmrec.logging_utils import get_logger
from hmrec.preranking.search_job import LocalCopies, local_copies
from hmrec.preranking.sources import R12_VECTORS
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder
from hmrec.ranking.context import RankingRun
from hmrec.ranking.dcn_inputs import Layout, layout_of, model_inputs, prepare_training
from hmrec.ranking.dcn_job import eval_model
from hmrec.ranking.dcn_order import queries_of
from hmrec.ranking.dcn_score import Scored, score_panel
from hmrec.ranking.dcn_train import ModelShape, Trained, train_seed
from hmrec.ranking.search_inputs import Features, index_of
from hmrec.ranking.wide import run_wide
from hmrec.tick_v2.chain_weeks import require_checkpoint, require_own, require_parent
from hmrec.tick_v2.monitoring import score_fields
from hmrec.tick_v2.settings import file_sha256
from hmrec.tick_v2.view import TickView, chain_week
from hmrec.union_search.parts import part_files

LOGGER = get_logger("tick_v2.steps_torch")
WIDE, SAMPLES = "wide", "samples"


# ---------------------------------------------------------------- the chains (c4)


def copy_bootstrap_checkpoint(view: TickView, chain: str) -> Path:
    """The first tick's checkpoint: the bootstrap's, copied into the work state; its file.

    The record is copied as it is (its "predicts" is the tick's week), so part C's week_model
    reads the copy as it read the frozen file.

    Raises:
        ValueError: If the checkpoint does not predict the tick's week, a copy differs, or the file
            does not name the bootstrap's last week itself (CheckpointWeekError).
    """
    plan = view.settings.chains[chain]
    source, sha256, record = located(view, plan.start)
    if record.get("predicts") != view.tick.week:
        raise ValueError(f"{plan.start} predicts {record.get('predicts')}, not {view.tick.week}")
    require_checkpoint(chain, source, chain_week(view, chain))
    folder = view.paths.state_root / "chains" / chain / source.parent.name
    record_file = folder.with_name(f"{folder.name}.json")
    if record_file.exists():
        return verified_folder(folder) / source.name
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / source.name
    staging = target.with_name(target.name + ".partial")
    staging.write_bytes(source.read_bytes())
    if file_sha256(staging) != sha256:
        raise ValueError(f"the copy of {plan.start} differs from its record")
    staging.rename(target)
    source_record = source.parent.with_name(f"{source.parent.name}.json")
    record_file.write_bytes(source_record.read_bytes())
    return verified_folder(folder) / source.name


def chain_step(view: TickView, chain: str, first: bool, r12_deterministic: bool) -> Path:
    """c4-chain-<chain>: the checkpoint that predicts the tick's week, in the work state.

    r12_deterministic: configs/v2/tick.yaml, r12_update.deterministic (v2-s6-m3).

    Raises:
        CheckpointWeekError: If the parent of the update, or the checkpoint in the work state (new,
            copied, or left by an earlier try), names another week than it should.
    """
    if first:
        file = copy_bootstrap_checkpoint(view, chain)
    else:
        require_parent(view, chain)
        run_t_chain(view, f"c4-chain-{chain}", chain, r12_deterministic)
        week = view.settings.chains[chain].update_weeks[-1]
        file = verified_folder(view.paths.state_root / "chains" / chain / week) / f"{week}.pt"
    require_own(view, chain)
    return file


# ---------------------------------------------------------------- o5-shard's torch steps


def candidates_step(view: TickView, shard: str, step: str) -> None:
    """One step of the shard's candidates (part C's week), in THIS process."""
    if step == R6_VECTORS_STEP:
        require_own(view, "r6")
    run_candidate_step(view, shard, step)


def week_step(view: TickView, shard: str, step: str) -> None:
    """One step of the shard's pre-ranking week (stage 4's V path), in THIS process."""
    if step == R12_VECTORS:
        require_own(view, "r12")
    run_week_step(view, shard, step)


def wide_step(view: TickView, shard: str) -> None:
    """The shard's wide table, in THIS process."""
    ranking, _ = week_view(view, shard)
    torch.set_num_threads(view.base.num_threads)
    run_wide(ranking, shard)


# ---------------------------------------------------------------- o4-dcn and o6-dcn


def local_pairs(view: TickView, week: str, copies: LocalCopies) -> list[tuple[Path, Path]]:
    """A training week's (wide part, sample part) pairs from the state that holds them, copied.

    Raises:
        ValueError: If the two folders hold another number of parts.
    """
    root = view.ranking_week_paths(week)
    wide = part_files(copies.folder(root.ranking_output_dir(week, WIDE)))
    samples = part_files(copies.folder(root.ranking_output_dir(week, SAMPLES)))
    if len(wide) != len(samples):
        raise ValueError(f"{week}: {len(wide)} wide parts against {len(samples)} sample parts")
    return list(zip(wide, samples, strict=True))


def train_c(
    view: TickView, ranking: RankingRun, copies: LocalCopies
) -> tuple[Trained, ModelShape, Layout, tuple[np.ndarray, np.ndarray]]:
    """C seed 42 trained on the tick's window (stage 5's training: hmrec.final_test.dcn.train)."""
    phase_a = dcn_view(view, ranking).settings.phase_a
    epochs, rate, cross_layers, seed = lock_training(view)
    layout = layout_of(ranking, phase_a.inputs)
    window = view.settings.windows[view.tick.week]
    index = index_of(
        [(week, local_pairs(view, week, copies)) for week in window], phase_a.inputs.negatives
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
    return trained, shape, layout, training.moments


def dcn_model(view: TickView) -> Path:
    """o4-dcn: C of the tick's week, trained and kept once; its folder.

    A non-finite loss stops the task in stage 4's training (the tick then goes on degraded).
    """
    torch_device(view.runtime)
    torch.set_num_threads(view.base.num_threads)
    week = view.tick.week
    folder = view.paths.final_test_dir(MODEL, week)
    if output_is_done(folder):
        return verified_folder(folder)
    ranking, _ = week_view(view, week)
    started = time.perf_counter()
    with local_copies() as copies:
        trained, shape, layout, moments = train_c(view, ranking, copies)
    staging = view.paths.final_test_staging_dir(view.run_id) / week / MODEL
    staging.mkdir(parents=True, exist_ok=False)
    save_model(staging, trained, (shape, layout), moments, view.settings.dcnv2_seed)
    blind = any(view.manifest.get(name).phase == "T" for name in view.settings.windows[week])
    commit_folder(
        staging,
        folder,
        dict(
            blind_fields(
                {
                    "target": week,
                    "window": list(view.settings.windows[week]),
                    "epochs": len(trained.snapshots),
                    "seed": view.settings.dcnv2_seed,
                    "train_seconds": time.perf_counter() - started,
                    "gpu_peak_gb": trained.gpu_peak_gb,
                    "run_id": view.run_id,
                },
                blind,
            )
        ),
    )
    return verified_folder(folder)


def saved_model(view: FinalTestRun, folder: Path) -> tuple[dict[str, Any], Layout, ModelShape]:
    """A kept model.pt: its payload, its layout and its shape (v2-s5-m2's reader).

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


def saved_model_scores(view: FinalTestRun, folder: Path, week: str) -> Path:
    """A week's panel scored by the C a committed folder holds, kept once; the scores' folder.

    The tick scores a shard with o4's C; v2-s6-m3's measurement on V4 (hmrec.kept_weeks) scores V4
    with the record's: one code.

    Args:
        view: Stage 5's context; its state holds the week's wide table and gets the scores.
        folder: The committed folder with the model (model.pt).
        week: The week, or the shard.
    """
    torch_device(view.runtime)
    torch.set_num_threads(view.base.num_threads)
    target = view.paths.final_test_dir(SCORES, week)
    if output_is_done(target):
        return verified_folder(target)
    payload, layout, shape = saved_model(view, folder)
    device = torch.device(view.runtime.device)
    model = eval_model(shape, payload["state_dict"], device)
    staging = view.paths.final_test_staging_dir(view.run_id) / week / SCORES
    staging.mkdir(parents=True, exist_ok=False)
    epochs, _, _, _ = lock_training(view)
    scored = [Scored(int(payload["seed"]), epochs, model, staging)]
    phase_a = view.phase_b.phase_a
    inputs = model_inputs(
        layout, (payload["means"].numpy(), payload["scales"].numpy()), phase_a.inputs.clip
    )
    started = time.perf_counter()
    with local_copies() as copies:
        parts = part_files(copies.folder(view.paths.ranking_output_dir(week, WIDE)))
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
            "target": week,
            "model_sha256": file_sha256(folder / MODEL_FILE),
            "seconds": time.perf_counter() - started,
            # The scores' sum and rows, for o8-publish's score mean (v2-s6-m2).
            **score_fields(staging),
            "run_id": view.run_id,
        },
    )
    return verified_folder(target)


def dcn_scores(view: TickView, shard: str) -> Path:
    """o6-dcn: the shard's panel scored by o4's C, kept once; its folder."""
    folder = verified_folder(view.paths.final_test_dir(MODEL, view.tick.week))
    return saved_model_scores(view, folder, shard)


def shard_predictions(view: TickView, shard: str) -> dict[str, Path]:
    """o6-dcn's Top-12: the five orders of the shard (stage 5's writer); their folders."""
    return write_week(view, shard)
