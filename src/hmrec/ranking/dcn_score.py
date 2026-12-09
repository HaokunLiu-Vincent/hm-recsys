"""The scoring of DCNv2 models on a target's panel (v2-s4-m2; docs/proposal.md §5.12).

One pass over the target's wide parts (its whole panel: 300 rows a query), every model of the
target scored on each part (every epoch of every seed): the part is read once (m1's
read_target_part, the raw reader), transformed once per block of score_batch_rows rows with the
target's training moments (stage 3's transform), and each model gives its logits block by block,
in eval mode (no dropout), as float32 (ported from the reference repository, commit 1de8da3,
src/hmrec/neural_ranker/score.py).

A measured part adds each model's AP@12 sums under its epoch (m1's measure: the top 12 rows of a
query by score DESC, then article_idx ASC, v1's AP@12, with m0's two slices), and the
pre-ranker's order once (the check against m0's record). The last epoch's scores of each seed are
kept, one parquet file per wide part: query_id, article_idx, score (float32).

A model with phase B's item ID (and attention) also reads, for each part, its rows' candidate
rows and history rows (`extras_of`, made once per part from its keys); the ID is never dropped
when scoring.

Torch side; no lightgbm.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from hmrec.gpu_compute.device import synchronize
from hmrec.preranking.cold_timing import Inputs, transform
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.search_inputs import Features, read_target_part
from hmrec.ranking.search_measure import (
    SCORE,
    Sums,
    add_prerank,
    add_sums,
    order_by_score,
    part_labels,
)
from hmrec.union_search.parts import part_name


@dataclass
class Scored:
    """One model's scoring: its seconds, its sums, and its kept parts (if it is kept).

    Attributes:
        seed: The training's seed.
        epoch: The epoch whose weights the model holds (1-based).
        model: The model, in eval mode on the device.
        keep: A folder for its scores (the last epoch of a kept training), or None.
        seconds: The seconds of its forward passes.
        sums: (epoch, slice) -> [queries, the sum of AP@12].
    """

    seed: int
    epoch: int
    model: nn.Module
    keep: Path | None
    seconds: float = 0.0
    sums: Sums = field(default_factory=dict)


@dataclass
class PanelClock:
    """The shared seconds of a panel's pass: reading, transforming, measuring."""

    table_read: float = 0.0
    transform: float = 0.0
    measure: float = 0.0
    rows: int = 0


# A part's phase B inputs: (candidate rows int64 [rows], history rows int64 [rows, L] or None).
PartExtras = tuple[np.ndarray, np.ndarray | None]


def block_extras(
    extras: PartExtras | None, rows: slice, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """The block's candidate rows and history rows on the device (empty without extras)."""
    if extras is None:
        return ()
    ids, history = extras
    id_tensor = torch.from_numpy(ids[rows]).to(device)
    if history is None:
        return (id_tensor,)
    return id_tensor, torch.from_numpy(history[rows]).to(device)


def logits_of(
    values: np.ndarray, inputs: Inputs, scored: Sequence[Scored],
    setup: tuple[torch.device, int, PanelClock], extras: PartExtras | None = None,
) -> list[np.ndarray]:  # fmt: skip
    """float32 [rows] logits of each model, block by block (one transform a block).

    A model that reads the item ID gets the block's rows of `extras`; the others do not.
    """
    device, block, clock = setup
    out = [np.empty(values.shape[0], dtype=np.float32) for _ in scored]
    with torch.inference_mode():
        for start in range(0, values.shape[0], block):
            began = time.perf_counter()
            numeric, codes = transform(values[start : start + block], inputs)
            tensors = (torch.from_numpy(numeric).to(device), torch.from_numpy(codes).to(device))
            more = block_extras(extras, slice(start, start + block), device)
            clock.transform += time.perf_counter() - began
            for position, item in enumerate(scored):
                began = time.perf_counter()
                reads_ids = bool(getattr(item.model, "uses_ids", False))
                logits = item.model(*tensors, *(more if reads_ids else ())).float().cpu().numpy()
                synchronize(device)
                out[position][start : start + logits.size] = logits
                item.seconds += time.perf_counter() - began
    return out


def keep_part(folder: Path, chunk: int, keys: pl.DataFrame, scores: np.ndarray) -> None:
    """Write one part's kept scores: query_id, article_idx, score (float32)."""
    frame = keys.select(QUERY_ID, ARTICLE_IDX).with_columns(pl.Series(SCORE, scores))
    frame.write_parquet(folder / part_name(chunk))


def score_panel(
    parts: Sequence[Path], scored: Sequence[Scored],
    setup: tuple[Features, Inputs, torch.device, int, int],
    labels: Mapping[str, pl.DataFrame] | None,
    extras_of: Callable[[pl.DataFrame], PartExtras] | None = None,
) -> tuple[Sums, PanelClock]:  # fmt: skip
    """Score the parts with every model (see the module docstring).

    Args:
        parts: The target's wide parts (local copies), in order.
        scored: The models; each one's seconds and sums are added to.
        setup: (the model's columns, the inputs with the training moments, the device, the rows
            per scoring block, k).
        labels: The week's labels by slice, or None for a part that reads no label.
        extras_of: A part's phase B inputs from its keys (None: no model reads them).

    Returns:
        The pre-ranker's sums (its check; empty without labels) and the shared seconds.
    """
    features, inputs, device, block, k = setup
    prerank: Sums = {}
    clock = PanelClock()
    for chunk, path in enumerate(parts):
        began = time.perf_counter()
        keys, values = read_target_part(path, features)
        extras = None if extras_of is None else extras_of(keys)
        clock.table_read += time.perf_counter() - began
        logits = logits_of(values, inputs, scored, (device, block, clock), extras)
        clock.rows += keys.height
        for item, scores in zip(scored, logits, strict=True):
            if item.keep is not None:
                keep_part(item.keep, chunk, keys, scores)
        if labels is None:
            continue
        began = time.perf_counter()
        labels_part = part_labels(labels, keys)
        add_prerank(prerank, keys, labels_part, k)
        for item, scores in zip(scored, logits, strict=True):
            add_sums(item.sums, item.epoch, order_by_score(keys, scores, k), labels_part, k)
        clock.measure += time.perf_counter() - began
    return prerank, clock
