"""Training R12, its tables and its checkpoints (v2-s2-m2; docs/proposal.md §5.5).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/sequential/train.py): one Adam step per batch of targets with R6's
multi-positive LogQ loss (v1's hmrec.recall.twotower.loss, by import). Each step:

    the batch's histories are gathered on the CPU (SequenceSamples.histories) and moved
    to the device; every distinct article of the batch is encoded once; each distinct
    target is one softmax column, the other targets of the same (customer, day) are
    masked as negatives; log Q is the article's share of the fit's targets.

Departures from the reference (docs/decisions.md, 2026-12-04, "v2-s2-m2 phase 1"):
    - the device is the v2 runtime's (cuda on the GPU profile, the CPU elsewhere); the
      reference read MPS's driver memory, which a CUDA or CPU run does not have;
    - a callback receives every epoch, so the search saves a checkpoint after each;
    - the process's true peak is checked after every epoch against the memory line
      (configs/base.yaml with the v2 runtime), and the fit stops above it;
    - checkpoints are written and loaded here (v1's save and load functions are typed for
      the two-tower model); a file is loaded only after its sha256 and its article codes
      are checked.

Torch side; no lightgbm.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hmrec.config import MemoryConfig, PreprocessConfig
from hmrec.data.id_maps import ARTICLE_IDX
from hmrec.data.metadata import scan_processed_parquet
from hmrec.locks import check_file_sha256
from hmrec.logging_utils import get_logger
from hmrec.memory import MemoryTracker, bytes_to_gb, read_process_peak_memory
from hmrec.paths import ProjectPaths
from hmrec.recall.twotower.data import (
    ARTICLE_CODE_COLUMNS,
    DeviceItemFeatures,
    ItemFeatureArrays,
    load_item_feature_arrays,
    synchronize,
    to_device_tensor,
)
from hmrec.recall.twotower.loss import article_log_q, multi_positive_logq_loss
from hmrec.recall.twotower.train import batch_slices, check_model_identity
from hmrec.recall_v2.sequential.data import SequenceSamples
from hmrec.recall_v2.sequential.model import SequentialModel, model_identity
from hmrec.recall_v2.sequential.settings import R12Config, R12TrainingConfig

LOGGER = get_logger("recall_v2.sequential.train")


@dataclass(frozen=True)
class ItemTables:
    """The item feature table (one row per article_idx, the padding row last) on the CPU.

    Attributes:
        items: CLIP and MiniLM vectors with their masks, and the article codes.
        n_articles: Real articles (the padding index).
    """

    items: ItemFeatureArrays
    n_articles: int


@dataclass(frozen=True)
class EpochResult:
    """One epoch of a fit.

    Attributes:
        epoch: 1, 2, ...
        steps: Optimiser steps of the epoch.
        seconds: Wall time of the epoch (the device synchronised at its end).
        mean_loss: The batch losses' mean, weighted by batch size (float64).
        process_max_rss_gb: The process's true peak so far.
    """

    epoch: int
    steps: int
    seconds: float
    mean_loss: float
    process_max_rss_gb: float


def load_item_tables(paths: ProjectPaths, preprocess: PreprocessConfig) -> ItemTables:
    """Read the articles (after the metadata check) and build the item feature table.

    Every architecture gets the whole table; sasrec_id does not read the content vectors.
    """
    articles = (
        scan_processed_parquet(paths.articles_file, paths.processed_metadata_file, preprocess)
        .select(ARTICLE_IDX, *ARTICLE_CODE_COLUMNS)
        .collect()
    )
    return ItemTables(load_item_feature_arrays(paths, preprocess, articles), articles.height)


def new_model(
    config: R12Config, tables: ItemTables, preprocess: PreprocessConfig
) -> SequentialModel:
    """A new model of the configuration, weights seeded by config.training.seed, on the CPU."""
    return SequentialModel(
        config,
        tables.n_articles,
        preprocess.embeddings.image_dim,
        preprocess.embeddings.text_dim,
        tables.items.codes,
    )


def tables_identity(config: R12Config, tables: ItemTables) -> dict[str, Any]:
    """The identity a checkpoint of this configuration and these tables must have."""
    return model_identity(config, tables.n_articles, tables.items.codes)


def training_step(
    model: SequentialModel,
    optimizer: torch.optim.Optimizer,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    features: DeviceItemFeatures,
    log_q: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """One Adam step; returns the batch's loss (detached, on the device).

    Args:
        model: The model (training mode).
        optimizer: Its Adam.
        batch: (history int64 [B, L], filled bool [B, L], target int64 [B], group int64 [B]).
        features: The item feature table on the device.
        log_q: float32 [n_articles + 1], log Q of the fit's targets.
        temperature: tau of the softmax.
    """
    history, valid_mask, targets, groups = batch
    optimizer.zero_grad(set_to_none=True)
    encoded = model.encode_batch(history, valid_mask, targets, features)
    loss = multi_positive_logq_loss(
        encoded.users,
        encoded.columns,
        encoded.target_column,
        groups,
        log_q[encoded.column_article_idx],
        temperature,
    )
    loss.backward()
    optimizer.step()
    return loss.detach()


def device_batch(
    samples: SequenceSamples, indices: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The batch of these examples on the device (IDs as int64 for the embeddings)."""
    history, valid = samples.histories(indices)
    return (
        to_device_tensor(history, device).long(),
        to_device_tensor(valid, device),
        to_device_tensor(samples.article_idx[indices], device).long(),
        to_device_tensor(samples.group_id[indices], device).long(),
    )


def run_epoch(
    model: SequentialModel,
    optimizer: torch.optim.Optimizer,
    order: np.ndarray,
    samples: SequenceSamples,
    features: DeviceItemFeatures,
    loss_settings: tuple[torch.Tensor, float, int],
) -> tuple[int, float]:
    """One pass over the rows in `order`; returns (steps, the weighted mean loss).

    Raises:
        FloatingPointError: If the epoch's loss is not finite.
    """
    log_q, temperature, batch_size = loss_settings
    device = features.codes.device
    n_batches = (order.size + batch_size - 1) // batch_size
    losses = torch.empty(n_batches, dtype=torch.float32, device=device)
    for step, part in enumerate(batch_slices(order.size, batch_size)):
        batch = device_batch(samples, order[part], device)
        losses[step] = training_step(model, optimizer, batch, features, log_q, temperature)
    synchronize(device)
    # One transfer per epoch; the mean in float64, each batch weighted by its size.
    weights = np.full(n_batches, batch_size, dtype=np.float64)
    weights[-1] = order.size - (n_batches - 1) * batch_size
    mean_loss = float(np.average(losses.cpu().numpy(), weights=weights))
    if not np.isfinite(mean_loss):
        raise FloatingPointError(f"the R12 training loss is not finite: {mean_loss}")
    return n_batches, mean_loss


def fit_sequences(
    model: SequentialModel,
    features: DeviceItemFeatures,
    samples: SequenceSamples,
    rows: np.ndarray,
    schedule: tuple[R12TrainingConfig, int, float, int],
    memory: MemoryConfig,
    on_epoch: Callable[[EpochResult], None] | None = None,
) -> list[EpochResult]:
    """Fit the model on the given example rows with a NEW Adam at a constant learning rate.

    The order of epoch e is a permutation drawn with numpy's generator seeded by
    (seed, shuffle_day, e); dropout is seeded with seed + shuffle_day once per fit, so a
    fit started again from the same weights gives the same update on the CPU. On a GPU a
    fit is not bit-reproducible (docs/proposal.md §4) with torch's usual algorithms; a weekly
    update may run with its deterministic ones (chain.update_runtime).

    Args:
        model: The model, on the device of `features`.
        features: The item feature table on the device.
        samples: The examples.
        rows: int [N], the rows of `samples` to fit (all for a base; new + replay for a
            weekly update).
        schedule: (training settings with the seed, epochs, learning rate, shuffle_day: 0
            for a base, the trained week's first day index for an update).
        memory: The memory line (limit_gb) and the tracker's sampling interval.
        on_epoch: Called after every epoch, with the model in training mode.

    Returns:
        One EpochResult per epoch.

    Raises:
        ValueError: If there is no row.
        MemoryError: If the process's true peak passes the memory line after an epoch.
    """
    training, epochs, learning_rate, shuffle_day = schedule
    if not rows.size:
        raise ValueError("no R12 training example with an earlier purchase")
    device = features.codes.device
    torch.manual_seed(training.seed + shuffle_day)
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=training.weight_decay
    )
    log_q = to_device_tensor(
        article_log_q(samples.article_idx[rows], int(features.codes.shape[0])), device
    )
    results: list[EpochResult] = []
    with MemoryTracker("R12 fit", LOGGER, memory.limit_gb, memory.sample_interval_seconds):
        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            order = np.random.default_rng([training.seed, shuffle_day, epoch]).permutation(rows)
            settings = (log_q, training.temperature, training.batch_size)
            steps, mean_loss = run_epoch(model, optimizer, order, samples, features, settings)
            peak = bytes_to_gb(read_process_peak_memory().process_max_rss_bytes)
            if peak > memory.limit_gb:
                raise MemoryError(
                    f"R12 fit: true peak {peak:.2f} GB passed the memory line {memory.limit_gb} GB"
                )
            result = EpochResult(epoch, steps, time.perf_counter() - started, mean_loss, peak)
            LOGGER.info(
                "R12 epoch %d/%d: %d steps in %.1f s, loss %.6f",
                epoch, epochs, steps, result.seconds, mean_loss,
            )  # fmt: skip
            results.append(result)
            if on_epoch is not None:
                on_epoch(result)
    model.eval()
    return results


def save_sequence_checkpoint(model: SequentialModel, path: Path, metadata: dict[str, Any]) -> None:
    """Save the weights (on the CPU) and the metadata; never overwrite a file.

    Args:
        model: The model.
        path: The new file.
        metadata: Plain values; must hold "model_identity" (model.model_identity).

    Raises:
        FileExistsError: If the file exists.
        ValueError: If the metadata has no model_identity.
    """
    if path.exists():
        raise FileExistsError(f"{path} exists; a checkpoint is never overwritten")
    if "model_identity" not in metadata:
        raise ValueError("a checkpoint's metadata holds its model_identity")
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    # Through JSON once, so the metadata holds plain values only (a date becomes its text).
    plain = json.loads(json.dumps(metadata, default=str))
    torch.save({"state_dict": state, "metadata": plain}, path)


def load_sequence_checkpoint(
    model: SequentialModel, path: Path, sha256: str, identity: dict[str, Any]
) -> dict[str, Any]:
    """Load a checkpoint into `model` after checking its sha256 and its identity.

    Args:
        model: A model of the checkpoint's configuration (weights are replaced).
        path: The file.
        sha256: Its recorded sha256 (checked FIRST: another file never reaches torch).
        identity: tables_identity of the current data and configuration.

    Returns:
        The checkpoint's metadata.

    Raises:
        ValueError: If the sha256 or the identity differs (the weights are not loaded).
    """
    check_file_sha256(path, sha256)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    check_model_identity(checkpoint["metadata"]["model_identity"], identity, path)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return checkpoint["metadata"]
