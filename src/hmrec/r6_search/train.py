"""Base training of one option of part B, and its vectors (v2-s2-m1; torch side).

docs/proposal.md §5.4. A GPU job (scripts/v2_r6_train.py --option NAME) trains one option
on the T4 with v1's training code (hmrec.recall.twotower.train.run_base_training: a new
random order per epoch seeded by (seed, epoch), the multi-positive LogQ loss, Adam with a
constant learning rate), saves a checkpoint after EVERY epoch, and then writes, for every
epoch, R6's vectors of each D week (the week's query customers and the whole catalog).
A CPU job scores them (hmrec.r6_search.measure).

The 1% alarm users are drawn with settings.alarm_seed from the option's arrays and kept
out of training; their loss is logged only. A model trained on the GPU is not
bit-reproducible: the margin seeds measure how far two trainings differ.

The reference V1_BASE is no training: v1's locked base model (epoch 4, checked by its
locked sha256) with v1's profile; it gets the same vectors, for the report.

Torch side; no lightgbm. Reads no label.
"""

import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import torch

from hmrec.config import TwoTowerConfig, load_catalog_config, parse_twotower_config
from hmrec.csv_records import append_row
from hmrec.gpu_compute.device import gpu_peak_memory_gb, reset_gpu_peak
from hmrec.locks import BASE_CHECKPOINT, file_sha256
from hmrec.logging_utils import get_logger
from hmrec.r6_search.arrays import read_option_arrays
from hmrec.r6_search.context import SearchRun
from hmrec.r6_search.models import (
    ModelTables,
    load_checked_model,
    load_model_tables,
    new_model,
    tables_identity,
    vector_counts,
    week_vectors,
)
from hmrec.r6_search.records import (
    TRAINING_COLUMNS,
    TRAINING_TABLE,
    VECTORS_COLUMNS,
    VECTORS_TABLE,
    commit_folder,
    output_is_done,
    output_record,
    part_table_file,
    verified_folder,
)
from hmrec.r6_search.settings import (
    V1_BASE,
    TrainingOption,
    array_key,
    option_config,
    option_profile,
)
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.locked import locked_checkpoint_file
from hmrec.recall.twotower.data import (
    items_to_device,
    profiles_to_device,
    samples_to_device,
)
from hmrec.recall.twotower.infer import TwoTowerResources
from hmrec.recall.twotower.loss import article_log_q
from hmrec.recall.twotower.train import (
    EpochResult,
    TrainingContext,
    TrainingSplit,
    epoch_metadata,
    run_base_training,
    save_checkpoint,
    split_alarm_users,
)
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.vectors import save_vectors

LOGGER = get_logger("r6_search.train")
TWOTOWER_SOURCE = "twotower"


def checkpoint_name(epoch: int) -> str:
    """The file of one epoch's checkpoint in a model folder, e.g. "epoch_4.pt"."""
    return f"epoch_{epoch}.pt"


def option_settings(option: TrainingOption) -> str:
    """The option's changes as text for the records, e.g. "temperature=0.03"."""
    return " ".join(f"{key}={value}" for key, value in option.changes) or "v1's locked settings"


def now_utc() -> str:
    """The time now in UTC, to the second."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------- training


def training_context(
    run: SearchRun, config: TwoTowerConfig, tables: ModelTables, device: torch.device
) -> tuple[TrainingContext, TrainingSplit]:
    """The device tensors of the option's arrays and the alarm split.

    Raises:
        ValueError: If the arrays were built with another article count.
    """
    arrays = read_option_arrays(run, config)
    padding = int(arrays.history.max(initial=tables.n_articles))
    if padding > tables.n_articles:
        raise ValueError(f"arrays {array_key(config)} hold an article above the padding index")
    split = split_alarm_users(
        arrays.customer_idx, config.training.alarm_user_share, run.settings.alarm_seed
    )
    log_q = article_log_q(arrays.article_idx[split.train_indices], tables.n_articles + 1)
    context = TrainingContext(
        samples=samples_to_device(arrays, device),
        profiles=profiles_to_device(tables.profiles, device),
        features=items_to_device(tables.items, device),
        log_q=torch.from_numpy(log_q).to(device),
        temperature=config.training.temperature,
        device=device,
    )
    return context, split


def epoch_row(
    run: SearchRun,
    option: TrainingOption,
    result: EpochResult,
    split: TrainingSplit,
    checkpoint_sha256: str,
    device: torch.device,
) -> dict[str, str]:
    """One row of r6_training_{option}.csv."""
    return {
        "run_id": run.run_id,
        "option": option.name,
        "role": option.role,
        "settings": option_settings(option),
        "seed": str(option.seed),
        "epoch": str(result.epoch),
        "steps": str(result.steps),
        "seconds": repr(result.seconds),
        "mean_train_loss": repr(result.mean_train_loss),
        "alarm_loss": repr(result.alarm_loss),
        "n_train_samples": str(int(split.train_indices.size)),
        "n_alarm_users": str(split.n_alarm_users),
        "sampled_peak_rss_gb": repr(result.peak_rss_gb),
        "gpu_peak_memory_gb": repr(gpu_peak_memory_gb(device)),
        "checkpoint_sha256": checkpoint_sha256,
        **run.runtime.columns(),
        **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": now_utc(),
    }


def train_option(run: SearchRun, option: TrainingOption) -> None:
    """Train the option for the configured epochs and commit every epoch's checkpoint.

    A model folder whose record exists is not trained again.
    """
    target = run.paths.r6_model_dir(option.name)
    if output_is_done(target):
        LOGGER.info("%s: trained by an earlier run; skipped", option.name)
        return
    device = torch.device(run.device)
    config = option_config(run.lock_config, option, run.device)
    tables = load_model_tables(run.paths, run.preprocess, option_profile(run.settings, option))
    context, split = training_context(run, config, tables, device)
    model = new_model(tables, config, run.preprocess).to(device)
    staged = run.paths.r6_staging_dir(run.run_id) / option.name
    staged.mkdir(parents=True, exist_ok=False)
    table = part_table_file(run.paths, TRAINING_TABLE, option.name)
    metadata = {
        "option": option.name,
        "role": option.role,
        "settings": option_settings(option),
        "config": asdict(config),
        "profile": list(option_profile(run.settings, option)),
        "arrays": array_key(config),
        "alarm_seed": run.settings.alarm_seed,
        "model_identity": tables_identity(tables),
        "device": run.device,
        "torch_version": torch.__version__,
        "git_commit": run.stamp.git_commit,
    }

    def save_epoch(epoch: int, result: EpochResult) -> None:
        path = staged / checkpoint_name(epoch)
        save_checkpoint(model, path, {**metadata, "epoch": epoch_metadata(result)})
        append_row(
            table,
            TRAINING_COLUMNS,
            epoch_row(run, option, result, split, file_sha256(path), device),
        )
        reset_gpu_peak(device)
        LOGGER.info(
            "%s epoch %d: %d steps in %.1f s, loss %.4f, alarm loss %.4f",
            option.name, epoch, result.steps, result.seconds, result.mean_train_loss,
            result.alarm_loss,
        )  # fmt: skip

    reset_gpu_peak(device)
    run_base_training(model, split, context, config.training, run.base.memory, save_epoch)
    del context
    commit_folder(
        staged, target, {key: value for key, value in metadata.items() if key != "model_identity"}
    )


# ---------------------------------------------------------------- vectors


def write_week_vectors(
    run: SearchRun,
    resources: TwoTowerResources,
    config: TwoTowerConfig,
    target_of: Callable[[str], Any],
    labels: tuple[str, int],
    inputs_of: Callable[[str], Any],
) -> None:
    """Every D week's vectors of one model, each committed with its record.

    Args:
        run: The job.
        resources: The loaded model.
        config: Its configuration (history length).
        target_of: fold -> the vectors folder.
        labels: (option, epoch) for the records and the table.
        inputs_of: fold -> the week's RecallInputs.
    """
    option, epoch = labels
    chunk = twotower_chunks(run.base).encode_queries
    table = part_table_file(run.paths, VECTORS_TABLE, option)
    for fold in run.settings.folds:
        target = target_of(fold)
        if output_is_done(target):
            continue
        started = time.perf_counter()
        queries = read_week_queries(run.stage2, fold)
        vectors = week_vectors(resources, config, queries, inputs_of(fold), chunk)
        staged = run.paths.r6_staging_dir(run.run_id) / f"{option}-{epoch}-{fold}"
        save_vectors(vectors, staged, TWOTOWER_SOURCE, fold, None, overwrite=False)
        commit_folder(
            staged, target, {"option": option, "epoch": epoch, "fold": fold, "run_id": run.run_id}
        )
        users, items = vector_counts(vectors)
        seconds = time.perf_counter() - started
        append_row(table, VECTORS_COLUMNS, {
            "run_id": run.run_id, "option": option, "epoch": str(epoch), "fold": fold,
            "users": str(users), "items": str(items), "seconds": repr(seconds),
            "git_commit": run.stamp.git_commit, "finished_at_utc": now_utc(),
        })  # fmt: skip
        LOGGER.info(
            "%s epoch %d %s: %d users, %d items in %.1f s",
            option,
            epoch,
            fold,
            users,
            items,
            seconds,
        )


def week_inputs_of(run: SearchRun) -> Callable[[str], Any]:
    """A function: fold -> the week's inputs as v1's channels read them (pool A(a))."""
    tables = load_shared_tables(run.paths, run.preprocess)
    catalog = load_catalog_config(run.paths.catalog_config_file)
    cache: dict[str, Any] = {}

    def inputs_of(fold: str) -> Any:
        if fold not in cache:
            cache[fold] = build_recall_inputs(
                tables, run.manifest.get(fold), run.preprocess, catalog
            )
        return cache[fold]

    return inputs_of


def option_vectors(run: SearchRun, option: TrainingOption, epochs: int) -> None:
    """The vectors of every epoch's checkpoint of a trained option, for every D week."""
    device = torch.device(run.device)
    config = option_config(run.lock_config, option, run.device)
    tables = load_model_tables(run.paths, run.preprocess, option_profile(run.settings, option))
    folder = verified_folder(run.paths.r6_model_dir(option.name))
    hashes = output_record(folder)["files"]
    inputs_of = week_inputs_of(run)
    for epoch in range(1, epochs + 1):
        name = checkpoint_name(epoch)
        resources = load_checked_model(
            tables, config, run.preprocess, folder / name, hashes[name], device
        )
        write_week_vectors(
            run, resources, config,
            lambda fold, epoch=epoch: run.paths.r6_vectors_dir(option.name, epoch, fold),
            (option.name, epoch), inputs_of,
        )  # fmt: skip


def reference_vectors(run: SearchRun) -> None:
    """V1_BASE: v1's locked base model (checked by its locked sha256) predicting every D week."""
    device = torch.device(run.device)
    config = parse_twotower_config(run.lock.channel.config)
    epoch = config.base_epoch
    tables = load_model_tables(run.paths, run.preprocess, run.settings.v1_profile)
    path = locked_checkpoint_file(run.paths, run.lock, BASE_CHECKPOINT)
    sha256 = run.lock.checkpoints[BASE_CHECKPOINT].sha256
    resources = load_checked_model(tables, config, run.preprocess, path, sha256, device)
    write_week_vectors(
        run, resources, config,
        lambda fold: run.paths.r6_vectors_dir(V1_BASE, epoch, fold),
        (V1_BASE, epoch), week_inputs_of(run),
    )  # fmt: skip


def epochs_of(config: TwoTowerConfig) -> int:
    """How many epochs a training of this configuration runs (v1's locked 6)."""
    return int(config.training.epochs)
