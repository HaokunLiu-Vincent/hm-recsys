"""R12's vectors of a week, and their files (v2-s2-m2; docs/proposal.md §5.5).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/sequential/infer.py: encode_vectors and the channel's vectors). A week's
vectors are every article of the catalog and the week's query customers with at least
one purchase before the anchor (their last L purchases, oldest first). A customer without
one gets no row, so no candidates.

Departures from the reference:
    - the device is the one the model and its tables are on (cuda or the CPU; the
      reference allowed the CPU or MPS);
    - the candidates are not made here: the search scores the saved vectors over A(a) with
      the torch path on the CPU (hmrec.gpu_compute.scoring; the user's rule of
      2026-12-03), where the reference used v1's numpy path;
    - the vectors are written with the four arrays of hmrec.vectors and a vectors.json of
      their own: v1's save_vectors accepts only the sources wals and twotower, and v1's
      code is not edited.

Torch side; no lightgbm.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hmrec.recall.base import CUSTOMER_IDX, OutputSpec, RecallInputs
from hmrec.recall.twotower.data import DeviceItemFeatures
from hmrec.recall_v2.sequential.data import chronological_histories
from hmrec.recall_v2.sequential.model import SequentialModel
from hmrec.recall_v2.sequential.settings import R12_CHANNEL
from hmrec.vectors import (
    ITEM_INDEX_FILE,
    ITEM_VECTORS_FILE,
    METADATA_FILE,
    USER_INDEX_FILE,
    USER_VECTORS_FILE,
    UserItemVectors,
)

R12_SPEC = OutputSpec(channel=R12_CHANNEL)
VECTORS_SOURCE = R12_CHANNEL


@torch.inference_mode()
def encode_vectors(
    model: SequentialModel,
    features: DeviceItemFeatures,
    customers: np.ndarray,
    history: np.ndarray,
    valid_mask: np.ndarray,
    chunk_size: int,
) -> UserItemVectors:
    """Encode the whole catalog and the customers with a history, in chunks.

    Args:
        model: The model in eval mode, on the device of `features`.
        features: The item feature table (one padding row last).
        customers: int32 [Q], sorted, distinct.
        history: int32 [Q, L], oldest first, padding index n_articles.
        valid_mask: bool [Q, L], the filled slots.
        chunk_size: Articles or customers per forward pass (customers also at most the
            training batch size).

    Returns:
        Article vectors float32 [n_articles, D] (every article) and customer vectors
        float32 [n_warm, D] (customers with at least one filled slot).

    Raises:
        ValueError: If the model is in training mode or the chunk size is not positive.
    """
    if chunk_size <= 0 or model.training:
        raise ValueError("R12 vectors need the model in eval mode and a positive chunk size")
    device = features.codes.device
    n_articles = features.codes.shape[0] - 1
    # One extra zero row makes the padding index a safe lookup. Every real article is
    # encoded once, however many histories it is in.
    catalog = torch.zeros((n_articles + 1, model.output_dim), device=device)
    for start in range(0, n_articles, chunk_size):
        end = min(start + chunk_size, n_articles)
        catalog[start:end] = model.item_tower(torch.arange(start, end, device=device), features)
    warm = np.flatnonzero(valid_mask.any(axis=1))
    user_vectors = np.empty((len(warm), model.output_dim), dtype=np.float32)
    size = min(chunk_size, model.config.training.batch_size)
    for start in range(0, len(warm), size):
        rows = warm[start : start + size]
        ids = torch.from_numpy(history[rows].astype(np.int64)).to(device)
        mask = torch.from_numpy(valid_mask[rows]).to(device)
        user_vectors[start : start + size] = model.encode_sequence(catalog[ids], mask).cpu().numpy()
    return UserItemVectors(
        customers[warm].astype(np.int32),
        user_vectors,
        np.arange(n_articles, dtype=np.int32),
        catalog[:n_articles].cpu().numpy(),
    )


def week_vectors(
    model: SequentialModel,
    features: DeviceItemFeatures,
    queries: pl.DataFrame,
    inputs: RecallInputs,
    chunk_size: int,
) -> UserItemVectors:
    """R12's vectors of one week: its query customers before the anchor, and the catalog.

    Args:
        model: The model in eval mode.
        features: The item feature table on the model's device.
        queries: One row per query; column customer_idx.
        inputs: The week's inputs (the anchor and the transactions; only t_dat < anchor
            is read, through hmrec.data.asof).
        chunk_size: As in encode_vectors.
    """
    customers = np.unique(queries[CUSTOMER_IDX].to_numpy()).astype(np.int32)
    history, mask = chronological_histories(
        inputs.transactions,
        customers,
        inputs.anchor,
        inputs.day_zero,
        model.config.history_length,
        int(features.codes.shape[0]) - 1,
    )
    return encode_vectors(model, features, customers, history, mask, chunk_size)


def save_sequence_vectors(vectors: UserItemVectors, folder: Path, fold: str) -> None:
    """Write the four arrays and vectors.json (last) into a folder that must not exist.

    Raises:
        FileExistsError: If the folder exists.
    """
    folder.mkdir(parents=True, exist_ok=False)
    np.save(folder / USER_INDEX_FILE, vectors.user_customer_idx)
    np.save(folder / USER_VECTORS_FILE, vectors.user_vectors)
    np.save(folder / ITEM_INDEX_FILE, vectors.item_article_idx)
    np.save(folder / ITEM_VECTORS_FILE, vectors.item_vectors)
    metadata = {
        "source": VECTORS_SOURCE,
        "fold": fold,
        "dim": vectors.dim,
        "n_users": int(vectors.user_customer_idx.size),
        "n_items": int(vectors.item_article_idx.size),
    }
    (folder / METADATA_FILE).write_text(json.dumps(metadata, indent=2, sort_keys=True))


def load_sequence_vectors(folder: Path, fold: str) -> UserItemVectors:
    """Read vectors written by save_sequence_vectors.

    Raises:
        ValueError: If they are not R12's vectors of `fold`, or a count differs.
    """
    metadata = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
    if metadata["source"] != VECTORS_SOURCE or metadata["fold"] != fold:
        raise ValueError(f"{folder} holds {metadata['source']} vectors of {metadata['fold']}")
    vectors = UserItemVectors(
        user_customer_idx=np.load(folder / USER_INDEX_FILE, allow_pickle=False),
        user_vectors=np.load(folder / USER_VECTORS_FILE, allow_pickle=False),
        item_article_idx=np.load(folder / ITEM_INDEX_FILE, allow_pickle=False),
        item_vectors=np.load(folder / ITEM_VECTORS_FILE, allow_pickle=False),
    )
    counts = (vectors.user_customer_idx.size, vectors.item_article_idx.size)
    if counts != (metadata["n_users"], metadata["n_items"]):
        raise ValueError(f"{folder}: {counts} users and items, the metadata says otherwise")
    return vectors
