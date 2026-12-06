"""Phase 1's time-only COLD-MLP run of v2-s3-m1: C0 (docs/proposal.md §5.8; torch side).

configs/v2/preranking_search.yaml: timing. No recall is computed and no label of an F week is
read; the models are not kept. On the T4, for the target (F1) on its four training weeks, the
COLD-MLP's default (the base group, 80 negatives, seed 42):

    inputs check   m0's reader and moments (hmrec.preranking.cold_timing.read_and_fit) against
                   the streamed moments and the prepared arrays (hmrec.preranking.cold_search):
                   the means and scales equal, and the bytes of the model's inputs equal (m0's
                   transform of every row against [values, flags] and the codes of the prepared
                   arrays, hashed in the same blocks); otherwise the run stops
                   (inputs_check_cold_mlp.csv)
    training       the default trained for its epochs with the new loop: seconds per epoch
    scoring        the target's table scored by every epoch's model in one pass (no measure)
    linear         the linear model for timing.linear_epochs epochs

The seconds go to timing_cold_mlp.csv (one row per phase), each step's memory to
timing_memory_cold_mlp.csv (m0's columns).

Torch side; no lightgbm.
"""

import hashlib
import time
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from hmrec.gpu_compute.device import gpu_peak_memory_gb
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.cold_search import (
    Inputs,
    Prepared,
    check_device,
    eval_models,
    fit_layout,
    neural_settings,
    prepare,
    train_epochs,
    week_batches,
)
from hmrec.preranking.cold_timing import fit_inputs, transform
from hmrec.preranking.search_context import SearchRun
from hmrec.preranking.search_inputs import TrainingIndex
from hmrec.preranking.search_job import (
    RESULTS,
    TargetClock,
    local_copies,
    read_table_part,
    table_parts,
    training_index,
)
from hmrec.preranking.search_plan import LINEAR, NeuralConfig, cold_default
from hmrec.preranking.training_rows import MEMORY_COLUMNS, read_training_rows, tracked_step
from hmrec.recall_diagnosis.records import write_new_table

ARM = "cold_mlp"
CHECK_COLUMNS = ("run_id", "target", "groups", "negatives", "train_rows", "means_equal",
                 "scales_equal", "m0_inputs_sha256", "prepared_inputs_sha256", "equal",
                 "git_commit")  # fmt: skip
PHASE_COLUMNS = (
    "run_id", "phase", "model", "rows", "epochs", "seconds", "seconds_per_epoch",
    "rows_per_second", "process_max_rss_gb", "gpu_peak_memory_gb", "git_commit",
)  # fmt: skip


def default_config(run: SearchRun) -> NeuralConfig:
    """The COLD-MLP's default on m0's base group (the time-only run's configuration)."""
    return cold_default(run.settings, run.settings.lightgbm.defaults.groups,
                        run.settings.cold_mlp.defaults.seed)  # fmt: skip


def m0_inputs(
    run: SearchRun, config: NeuralConfig, memory: list[dict[str, str]]
) -> tuple[Inputs, str]:
    """m0's moments and the sha256 of m0's transform of every row (blocks of read_block_rows)."""
    settings = neural_settings(run, config)
    target = run.settings.timing.target
    names = run.prerank.columns.of_groups(config.groups)
    with tracked_step(run.prerank, ARM, "m0 read_samples", memory) as note:
        rows = read_training_rows(run.prerank, run.settings.training_weeks(target), names,
                                  config.negatives)  # fmt: skip
        note.rows = int(rows.labels.size)
    with tracked_step(run.prerank, ARM, "m0 inputs", memory) as note:
        inputs = fit_inputs(run.prerank, rows, settings)
        digest = hashlib.sha256()
        for start in range(0, rows.values.shape[0], settings.read_block_rows):
            numeric, codes = transform(rows.values[start : start + settings.read_block_rows],
                                       inputs)  # fmt: skip
            digest.update(numeric.tobytes())
            digest.update(codes.tobytes())
        note.rows = int(rows.labels.size)
    return inputs, digest.hexdigest()


def prepared_digest(prepared: Prepared, block: int) -> str:
    """The sha256 of the prepared arrays as m0's transform gives them (in the same blocks)."""
    digest = hashlib.sha256()
    for start in range(0, prepared.standard.shape[0], block):
        rows = slice(start, start + block)
        numeric = np.concatenate([prepared.standard[rows],
                                  prepared.flags[rows].astype(np.float32)], axis=1)  # fmt: skip
        digest.update(numeric.tobytes())
        digest.update(prepared.codes[rows].astype(np.int64).tobytes())
    return digest.hexdigest()


def inputs_check(
    run: SearchRun, config: NeuralConfig, memory: list[dict[str, str]]
) -> tuple[TrainingIndex, Inputs, Prepared, float]:
    """The inputs check (see the module docstring); returns the prepared rows and its seconds.

    Raises:
        ValueError: If the moments or the inputs' bytes differ.
    """
    settings = neural_settings(run, config)
    old, old_digest = m0_inputs(run, config, memory)
    target = run.settings.timing.target
    names = run.prerank.columns.of_groups(config.groups)
    started = time.perf_counter()
    with local_copies() as copies, tracked_step(run.prerank, ARM, "prepare", memory) as note:
        index = training_index(run, target, (config.negatives, config.depth), copies)
        inputs = fit_layout(run, index, names, settings)
        prepared = prepare(index, names, inputs, settings.read_block_rows)
        note.rows = index.rows
        note.array_bytes = sum(array.nbytes for array in vars(prepared).values())
    seconds = time.perf_counter() - started
    new_digest = prepared_digest(prepared, settings.read_block_rows)
    means_equal = bool(np.array_equal(old.means, inputs.means))
    scales_equal = bool(np.array_equal(old.scales, inputs.scales))
    equal = means_equal and scales_equal and old_digest == new_digest
    row = {"run_id": run.run_id, "target": target, "groups": " ".join(config.groups),
           "negatives": str(config.negatives), "train_rows": str(index.rows),
           "means_equal": str(means_equal), "scales_equal": str(scales_equal),
           "m0_inputs_sha256": old_digest, "prepared_inputs_sha256": new_digest,
           "equal": str(equal), "git_commit": run.prerank.stamp.git_commit}  # fmt: skip
    write_new_table(run.paths.state_root / RESULTS / "inputs_check_cold_mlp.csv", CHECK_COLUMNS,
                    [row])  # fmt: skip
    if not equal:
        raise ValueError(f"the prepared inputs differ from m0's: {row}")
    return index, inputs, prepared, seconds


def phase_row(
    run: SearchRun, phase: tuple[str, str], counts: tuple[int, int], seconds: float
) -> dict[str, str]:
    """One row of timing_cold_mlp.csv (phase, model; rows, epochs; seconds)."""
    rows, epochs = counts
    device = torch.device(run.prerank.runtime.device)
    return {"run_id": run.run_id, "phase": phase[0], "model": phase[1], "rows": str(rows),
            "epochs": str(epochs), "seconds": repr(seconds),
            "seconds_per_epoch": repr(seconds / max(epochs, 1)),
            "rows_per_second": repr(rows * max(epochs, 1) / max(seconds, 1e-9)),
            "process_max_rss_gb": memory_peak(),
            "gpu_peak_memory_gb": repr(gpu_peak_memory_gb(device)),
            "git_commit": run.prerank.stamp.git_commit}  # fmt: skip


def memory_peak() -> str:
    """The process's true peak so far, in GB."""
    return repr(read_process_peak_memory().process_max_rss_gb)


def time_scoring(
    run: SearchRun, models: list[tuple[int, torch.nn.Module]], inputs: Inputs, block: int
) -> tuple[int, float, float, float]:
    """(rows, seconds reading, transforming, and of the models' forward passes) on the table."""
    device = torch.device(run.prerank.runtime.device)
    clock = TargetClock()
    names = run.prerank.columns.of_groups(default_config(run).groups)
    transform_seconds, read_seconds, rows = 0.0, 0.0, 0
    with torch.inference_mode(), local_copies() as copies:
        for path in table_parts(run, run.settings.timing.target, copies):
            began = time.perf_counter()
            _, values = read_table_part(path, names)
            read_seconds += time.perf_counter() - began
            for start in range(0, values.shape[0], block):
                began = time.perf_counter()
                numeric, codes = transform(values[start : start + block], inputs)
                tensors = (torch.from_numpy(numeric).to(device), torch.from_numpy(codes).to(device))
                transform_seconds += time.perf_counter() - began
                for point, model in models:
                    began = time.perf_counter()
                    model(*tensors).cpu()
                    clock.score[point] = clock.score.get(point, 0.0) + time.perf_counter() - began
            rows += values.shape[0]
    return rows, read_seconds, transform_seconds, sum(clock.score.values())


def run_cold_check(run: SearchRun) -> dict[str, Any]:
    """The inputs check, the training, the scoring and the linear epoch (module docstring)."""
    check_device(run, run.settings.cold_mlp.machine)
    if (run.paths.state_root / RESULTS / "timing_cold_mlp.csv").exists():
        raise ValueError("the time-only COLD-MLP run has run already")
    torch.set_num_threads(run.prerank.base.num_threads)
    memory: list[dict[str, str]] = []
    config = default_config(run)
    settings = neural_settings(run, config)
    device = torch.device(run.prerank.runtime.device)
    index, inputs, prepared, prepare_seconds = inputs_check(run, config, memory)
    batches = week_batches(index, settings.batch_rows)
    phases = [phase_row(run, ("prepare", ARM), (index.rows, 0), prepare_seconds)]
    with tracked_step(run.prerank, ARM, "train", memory):
        trained = train_epochs(config.model, (prepared, batches, inputs), settings, device)
    phases.append(phase_row(run, ("train", ARM), (index.rows, len(trained.seconds)),
                            sum(trained.seconds)))  # fmt: skip
    models = eval_models(config.model, inputs, settings, dict(enumerate(trained.snapshots, 1)),
                         device)  # fmt: skip
    with tracked_step(run.prerank, ARM, "score", memory):
        timed = time_scoring(run, models, inputs, settings.score_batch_rows)
    rows, read, transform_seconds, forward = timed
    phases.append(phase_row(run, ("score_read", ARM), (rows, 1), read))
    phases.append(phase_row(run, ("score_transform", ARM), (rows, 1), transform_seconds))
    phases.append(phase_row(run, ("score_forward_all_epochs", ARM), (rows, len(models)), forward))
    linear = replace(settings, epochs=run.settings.timing.linear_epochs)
    with tracked_step(run.prerank, LINEAR, "train", memory):
        linear_trained = train_epochs(LINEAR, (prepared, batches, inputs), linear, device)
    phases.append(phase_row(run, ("train", LINEAR), (index.rows, len(linear_trained.seconds)),
                            sum(linear_trained.seconds)))  # fmt: skip
    results = run.paths.state_root / RESULTS
    write_new_table(results / "timing_cold_mlp.csv", PHASE_COLUMNS, phases)
    write_new_table(results / "timing_memory_cold_mlp.csv", MEMORY_COLUMNS, memory)
    return {"phases": phases, "losses": trained.losses}
