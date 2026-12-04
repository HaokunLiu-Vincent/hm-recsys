"""The speed of R12's default on the job's device (v2-s2-m2; torch side).

The user's answer to phase 1 (docs/decisions.md, 2026-12-04): one CPU job trains the default
(sasrec_id with history 20, seed 42) for one epoch on c4-highcpu-16, so that
docs/final_report.md §9 has R12's time per step and cost per epoch on the T4 against the CPU.
It measures speed only and selects nothing: it saves no model and no vectors, so no week job
measures it, and every training of the search stays on the T4. The T4's numbers are the
first epoch of the default's own training (r12_training_sasrec_id_h20.csv): the same
examples in the same order (the permutation of epoch 1 is seeded by (seed, 0, 1)).

Writes only r12_timing_{key}.csv. Reads no label. Torch side; no lightgbm.
"""

import time
from dataclasses import replace
from datetime import UTC, datetime

import torch

from hmrec.csv_records import append_row
from hmrec.logging_utils import get_logger
from hmrec.r6_search.records import part_table_file
from hmrec.r12_search.context import R12Run
from hmrec.r12_search.records import TIMING_COLUMNS, TIMING_TABLE
from hmrec.r12_search.settings import default_name, find_training, training_config
from hmrec.r12_search.train import training_samples
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_v2.sequential.chain import fit_base
from hmrec.recall_v2.sequential.train import EpochResult, load_item_tables, new_model

LOGGER = get_logger("r12_search.timing")


def run_timing(run: R12Run, key: str, epochs: int) -> list[dict[str, str]]:
    """Train the default for `epochs` epochs on the job's device and record each epoch.

    Args:
        run: The job.
        key: The table's key, e.g. "cpu" (r12_timing_cpu.csv).
        epochs: Epochs to time (the user's answer: 1).

    Returns:
        The rows written, one per epoch.

    Raises:
        ValueError: If epochs is not between 1 and the default's planned epochs.
    """
    if not 1 <= epochs <= run.settings.epochs:
        raise ValueError(f"time 1 to {run.settings.epochs} epochs, got {epochs}")
    training = find_training(run.settings, default_name(run.settings))
    full = training_config(run.settings, training)
    config = replace(full, training=replace(full.training, epochs=epochs))
    tables = load_item_tables(run.paths, run.preprocess)
    samples, samples_seconds = training_samples(run, config, tables)
    device = torch.device(run.device)
    model = new_model(config, tables, run.preprocess).to(device)
    features = items_to_device(tables.items, device)
    table = part_table_file(run.paths, TIMING_TABLE, key)
    rows: list[dict[str, str]] = []

    def record(result: EpochResult) -> None:
        row = {
            "run_id": run.run_id, "key": key, "option": training.name,
            "epoch": str(result.epoch), "steps": str(result.steps),
            "seconds": repr(result.seconds),
            "ms_per_step": repr(1000.0 * result.seconds / result.steps),
            "mean_train_loss": repr(result.mean_loss), "n_samples": str(samples.n_samples),
            "samples_seconds": repr(samples_seconds),
            "process_max_rss_gb": repr(result.process_max_rss_gb),
            **run.runtime.columns(), **run.runtime.device_columns(),
            "git_commit": run.stamp.git_commit,
            "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        }  # fmt: skip
        append_row(table, TIMING_COLUMNS, row)
        rows.append(row)
        LOGGER.info("timing %s epoch %d: %s ms per step", key, result.epoch, row["ms_per_step"])

    started = time.perf_counter()
    fit_base(model, features, samples, config, run.base.memory, record)
    LOGGER.info("timing %s: %d epochs in %.1f s", key, epochs, time.perf_counter() - started)
    return rows
