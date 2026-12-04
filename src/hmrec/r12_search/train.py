"""Base training of one option of part B, and its vectors (v2-s2-m2; torch side).

docs/proposal.md §5.5. A GPU job (scripts/v2_r12_train.py --option NAME):

    1. builds the base's examples on the CPU: the targets of [D1 - 182 days, D1) with at
       least one earlier purchase (checked: no target on or after D1's anchor);
    2. trains on the job's device (the T4) for the planned epochs, saving a checkpoint
       after EVERY epoch and one row of r12_training_{option}.csv per epoch;
    3. writes, for every epoch, R12's vectors of every D week: the week's query customers
       with a purchase before its anchor, and the whole catalog.

A CPU job scores them (hmrec.r12_search.measure). Outputs and records are those of the
search of R6 (hmrec.r6_search.records), in {state}/r12_search/. Reads no label.

Torch side; no lightgbm.
"""

import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from hmrec.config import load_catalog_config
from hmrec.csv_records import append_row
from hmrec.data.day_index import date_to_day_index
from hmrec.data.metadata import scan_processed_parquet
from hmrec.gpu_compute.device import gpu_peak_memory_gb, reset_gpu_peak
from hmrec.locks import file_sha256
from hmrec.logging_utils import get_logger
from hmrec.r6_search.records import (
    commit_folder,
    output_is_done,
    output_record,
    part_table_file,
    verified_folder,
)
from hmrec.r12_search.context import R12Run
from hmrec.r12_search.records import (
    TRAINING_COLUMNS,
    TRAINING_TABLE,
    VECTORS_COLUMNS,
    VECTORS_TABLE,
)
from hmrec.r12_search.settings import BaseTraining, training_config
from hmrec.recall.base import RecallInputs
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_v2.sequential.chain import base_samples, fit_base
from hmrec.recall_v2.sequential.data import SequenceSamples
from hmrec.recall_v2.sequential.infer import save_sequence_vectors, week_vectors
from hmrec.recall_v2.sequential.model import SequentialModel
from hmrec.recall_v2.sequential.settings import R12Config
from hmrec.recall_v2.sequential.train import (
    EpochResult,
    ItemTables,
    load_item_tables,
    load_sequence_checkpoint,
    new_model,
    save_sequence_checkpoint,
    tables_identity,
)
from hmrec.vectors import UserItemVectors

LOGGER = get_logger("r12_search.train")


def checkpoint_name(epoch: int) -> str:
    """The file of one epoch's checkpoint in a model folder, e.g. "epoch_4.pt"."""
    return f"epoch_{epoch}.pt"


def now_utc() -> str:
    """The time now in UTC, to the second."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def training_samples(
    run: R12Run, config: R12Config, tables: ItemTables
) -> tuple[SequenceSamples, float]:
    """The base's examples and the seconds their build took.

    Raises:
        ValueError: If a target is on or after the first D week's anchor.
    """
    started = time.perf_counter()
    first = run.manifest.get(run.settings.folds[0])
    transactions = scan_processed_parquet(
        run.paths.transactions_file, run.paths.processed_metadata_file, run.preprocess
    )
    samples = base_samples(transactions, config, first, run.preprocess.day_zero, tables.n_articles)
    anchor_day = date_to_day_index(first.anchor, run.preprocess.day_zero)
    if samples.n_samples and int(samples.t_dat_day.max()) >= anchor_day:
        raise ValueError(f"a base target is on or after {first.name}'s anchor")
    return samples, time.perf_counter() - started


def epoch_row(
    run: R12Run,
    training: BaseTraining,
    result: EpochResult,
    sizes: tuple[int, float, str],
) -> dict[str, str]:
    """One row of r12_training_{option}.csv; sizes = (examples, their build seconds, sha256)."""
    n_samples, samples_seconds, sha256 = sizes
    return {
        "run_id": run.run_id, "option": training.name, "role": training.role,
        "architecture": training.architecture, "history_length": str(training.history_length),
        "seed": str(training.seed), "epoch": str(result.epoch), "steps": str(result.steps),
        "seconds": repr(result.seconds), "mean_train_loss": repr(result.mean_loss),
        "n_samples": str(n_samples), "samples_seconds": repr(samples_seconds),
        "process_max_rss_gb": repr(result.process_max_rss_gb),
        "gpu_peak_memory_gb": repr(gpu_peak_memory_gb(torch.device(run.device))),
        "checkpoint_sha256": sha256, **run.runtime.columns(), **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit, "finished_at_utc": now_utc(),
    }  # fmt: skip


def train_option(run: R12Run, training: BaseTraining) -> None:
    """Train the option for the planned epochs and commit every epoch's checkpoint.

    A model folder whose record exists is not trained again.
    """
    target = run.paths.r12_model_dir(training.name)
    if output_is_done(target):
        LOGGER.info("%s: trained by an earlier run; skipped", training.name)
        return
    device = torch.device(run.device)
    config = training_config(run.settings, training)
    tables = load_item_tables(run.paths, run.preprocess)
    samples, samples_seconds = training_samples(run, config, tables)
    n_samples = samples.n_samples
    LOGGER.info("%s: %d examples in %.1f s", training.name, samples.n_samples, samples_seconds)
    model = new_model(config, tables, run.preprocess).to(device)
    features = items_to_device(tables.items, device)
    staged = run.paths.r12_staging_dir(run.run_id) / training.name
    staged.mkdir(parents=True, exist_ok=False)
    table = part_table_file(run.paths, TRAINING_TABLE, training.name)
    metadata: dict[str, Any] = {
        "option": training.name, "role": training.role, "config": asdict(config),
        "model_identity": tables_identity(config, tables), "n_samples": samples.n_samples,
        "device": run.device, "torch_version": torch.__version__,
        "git_commit": run.stamp.git_commit,
    }  # fmt: skip

    def save_epoch(result: EpochResult) -> None:
        path = staged / checkpoint_name(result.epoch)
        save_sequence_checkpoint(model, path, {**metadata, "epoch": asdict(result)})
        sizes = (n_samples, samples_seconds, file_sha256(path))
        append_row(table, TRAINING_COLUMNS, epoch_row(run, training, result, sizes))
        reset_gpu_peak(device)

    reset_gpu_peak(device)
    fit_base(model, features, samples, config, run.base.memory, save_epoch)
    del samples
    commit_folder(
        staged, target, {key: value for key, value in metadata.items() if key != "model_identity"}
    )


# ---------------------------------------------------------------- vectors


def week_inputs_of(run: R12Run) -> Callable[[str], RecallInputs]:
    """A function: fold -> the week's inputs as v1's channels read them (pool A(a))."""
    tables = load_shared_tables(run.paths, run.preprocess)
    catalog = load_catalog_config(run.paths.catalog_config_file)
    cache: dict[str, RecallInputs] = {}

    def inputs_of(fold: str) -> RecallInputs:
        if fold not in cache:
            cache[fold] = build_recall_inputs(
                tables, run.manifest.get(fold), run.preprocess, catalog
            )
        return cache[fold]

    return inputs_of


def load_trained(
    run: R12Run, config: R12Config, tables: ItemTables, folder_and_file: tuple[Path, str]
) -> SequentialModel:
    """A checkpoint of a verified output folder, on the job's device, in eval mode."""
    folder, name = folder_and_file
    model = new_model(config, tables, run.preprocess)
    sha256 = output_record(folder)["files"][name]
    load_sequence_checkpoint(model, folder / name, sha256, tables_identity(config, tables))
    return model.to(torch.device(run.device)).eval()


def commit_week_vectors(
    run: R12Run, vectors: UserItemVectors, target: Path, labels: tuple[str, str]
) -> None:
    """Write a week's vectors to the staging area and commit them with their record."""
    option, fold = labels
    staged = run.paths.r12_staging_dir(run.run_id) / f"{option}-{target.parent.name}-{fold}"
    save_sequence_vectors(vectors, staged, fold)
    commit_folder(staged, target, {"option": option, "fold": fold, "run_id": run.run_id})


def option_vectors(run: R12Run, training: BaseTraining) -> None:
    """The vectors of every epoch's checkpoint of a trained option, for every D week."""
    config = training_config(run.settings, training)
    tables = load_item_tables(run.paths, run.preprocess)
    features = items_to_device(tables.items, torch.device(run.device))
    folder = verified_folder(run.paths.r12_model_dir(training.name))
    inputs_of = week_inputs_of(run)
    chunk = twotower_chunks(run.base).encode_queries
    table = part_table_file(run.paths, VECTORS_TABLE, training.name)
    for epoch in range(1, run.settings.epochs + 1):
        model = load_trained(run, config, tables, (folder, checkpoint_name(epoch)))
        for fold in run.settings.folds:
            target = run.paths.r12_vectors_dir(training.name, epoch, fold)
            if output_is_done(target):
                continue
            started = time.perf_counter()
            queries = read_week_queries(run.stage2, fold)
            vectors = week_vectors(model, features, queries, inputs_of(fold), chunk)
            commit_week_vectors(run, vectors, target, (training.name, fold))
            seconds = time.perf_counter() - started
            append_row(table, VECTORS_COLUMNS, {
                "run_id": run.run_id, "option": training.name, "epoch": str(epoch),
                "fold": fold, "users": str(vectors.user_customer_idx.size),
                "items": str(vectors.item_article_idx.size), "seconds": repr(seconds),
                "git_commit": run.stamp.git_commit, "finished_at_utc": now_utc(),
            })  # fmt: skip
            LOGGER.info("%s epoch %d %s: vectors in %.1f s", training.name, epoch, fold, seconds)
