"""The training of a DCNv2 model (v2-s4-m2; docs/proposal.md §5.12; torch side).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/neural_ranker/train.py: train_dcnv2, model.py: train_batch), with stage 3's loss
(hmrec.preranking.cold_mlp.ranking_loss_from, the reference's ranking_loss):

    seed        torch.manual_seed(seed) (the initial weights, the dropout) and one NumPy
                generator of the seed (the data order, hmrec.ranking.dcn_order)
    optimiser   AdamW(learning rate, weight decay), PyTorch's other defaults
    schedule    CosineAnnealingLR(T_max = the configured epochs), stepped once after each epoch:
                epoch e of E trains at lr (1 + cos(pi (e - 1) / E)) / 2
    a batch     its rows gathered from the prepared arrays, [values, flags] as float32, the
                codes as int64, the loss
                L = (1 - w) mean row BCE + w mean over the batch's queries of
                    [logsumexp of the query's logits - mean logit of its positives]
                one AdamW step
    an epoch    one permutation of the queries; its model is kept (a copy of the weights on the
                CPU), with its mean batch loss, the rate it trained at and its seconds

A run of fewer epochs than the schedule's (unit-cpu: 1) stops after them; the schedule is still
the configured one, so its first epoch trains as the first epoch of a full run.

Phase B's options (hmrec.ranking.dcn_model.ModelExtras) take two more inputs a row: its candidate's
row of the item ID's table, and (with the attention) its history's rows. Each epoch draws the ID
dropout first (hmrec.ranking.dcn_ids.dropout_rows) from the dropout's own generator,
default_rng([seed, stream]), so the data order's generator draws exactly what it draws without
the ID: a candidate with the ID gets the same batches as every other candidate with that seed.

Torch side; no lightgbm.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from hmrec.gpu_compute.device import gpu_peak_memory_gb, reset_gpu_peak, synchronize
from hmrec.preranking.cold_mlp import ranking_loss_from
from hmrec.preranking.cold_search import Prepared
from hmrec.ranking.dcn_history import RowHistories
from hmrec.ranking.dcn_ids import dropout_rows
from hmrec.ranking.dcn_model import Dcnv2, ModelExtras
from hmrec.ranking.dcn_order import Queries, ShuffledBatch, epoch_batches
from hmrec.ranking.dcn_settings import DcnModel, DcnTraining


@dataclass
class Trained:
    """A training's kept models and what each epoch did.

    Attributes:
        snapshots: The weights after each epoch, on the CPU.
        rates: The learning rate each epoch trained at.
        losses: Each epoch's mean batch loss.
        seconds: Each epoch's seconds (the device synchronised at its end).
        batches: The batches of an epoch.
        gpu_peak_gb: The GPU's peak memory of the training (0 on the CPU).
    """

    snapshots: list[dict[str, torch.Tensor]] = field(default_factory=list)
    rates: list[float] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)
    batches: int = 0
    gpu_peak_gb: float = 0.0


@dataclass(frozen=True)
class ModelShape:
    """What builds a model: the numeric columns, the code tables, the embedding width, the model.

    `extras` holds phase B's item ID table and attention (None: phase A's model).
    """

    value_columns: int
    cardinalities: tuple[int, ...]
    embedding_dim: int
    model: DcnModel
    extras: ModelExtras | None = None

    def build(self) -> Dcnv2:
        """A new model (its weights from torch's current random state)."""
        return Dcnv2(self.value_columns, self.cardinalities, self.embedding_dim, self.model,
                     self.extras)  # fmt: skip


@dataclass(frozen=True)
class TrainExtras:
    """Phase B's inputs of the training rows.

    Attributes:
        ids: int64 [N]: each training row's candidate row of the item ID's table.
        history: The rows' histories (with the attention), or None.
        dropout: The ID dropout's rate.
        unknown_row: The row a dropped ID becomes.
        stream: The dropout's generator is default_rng([seed, stream]).
    """

    ids: np.ndarray
    history: RowHistories | None
    dropout: float
    unknown_row: int
    stream: int


def extra_tensors(
    extras: tuple[np.ndarray, RowHistories | None] | None, rows: np.ndarray, device: torch.device
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The batch's candidate rows (int64 [B]) and history rows (int64 [B, L]), or None."""
    if extras is None:
        return None, None
    ids, history = extras
    id_tensor = torch.from_numpy(ids[rows]).to(device)
    if history is None:
        return id_tensor, None
    return id_tensor, torch.from_numpy(history.rows[history.index[rows]]).to(device)


def cosine_rates(learning_rate: float, epochs: int) -> list[float]:
    """The rate of each epoch of a cosine over `epochs`, stepped per epoch (see the docstring)."""
    return [learning_rate * (1 + np.cos(np.pi * epoch / epochs)) / 2 for epoch in range(epochs)]


def batch_tensors(
    prepared: Prepared, batch: ShuffledBatch, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """The batch on the device: [values, flags] float32, codes int64, labels, the gathers."""
    rows = batch.rows
    numeric = torch.cat((torch.from_numpy(prepared.standard[rows]).to(device),
                         torch.from_numpy(prepared.flags[rows]).to(device).to(torch.float32)),
                        dim=1)  # fmt: skip
    codes = torch.from_numpy(prepared.codes[rows]).to(device).long()
    labels = torch.from_numpy(prepared.labels[rows]).to(device)
    gathers = [torch.from_numpy(gather).to(device) for gather in batch.gathers]
    return numeric, codes, labels, gathers


def train_epoch(
    model: Dcnv2, optimiser: torch.optim.Optimizer, data: tuple[Prepared, Queries],
    setup: tuple[np.random.Generator, DcnTraining, torch.device],
    extras: tuple[np.ndarray, RowHistories | None] | None = None,
) -> tuple[float, int]:  # fmt: skip
    """One epoch; returns its mean batch loss and its batches.

    Args:
        model: The model, in train mode.
        optimiser: Its AdamW.
        data: The prepared training rows and their queries.
        setup: (the data order's generator, the training settings, the device).
        extras: Phase B's (the epoch's candidate rows after the dropout, the histories), or None.

    Raises:
        ValueError: If the mean loss is not finite.
    """
    prepared, queries = data
    generator, settings, device = setup
    losses = []
    for batch in epoch_batches(queries, generator, settings.batch_rows):
        numeric, codes, labels, gathers = batch_tensors(prepared, batch, device)
        ids, history = extra_tensors(extras, batch.rows, device)
        optimiser.zero_grad(set_to_none=True)
        logits = model(numeric, codes) if ids is None else model(numeric, codes, ids, history)
        loss = ranking_loss_from(logits, labels, (int(batch.sizes.size), gathers),
                                 settings.listwise_weight)  # fmt: skip
        loss.backward()
        optimiser.step()
        losses.append(loss.detach())
    mean = float(torch.stack(losses).mean().item())
    if not np.isfinite(mean):
        raise ValueError("a non-finite training loss")
    return mean, len(losses)


def epoch_extras(
    extras: TrainExtras | None, generator: np.random.Generator | None
) -> tuple[np.ndarray, RowHistories | None] | None:
    """One epoch's candidate rows (a new dropout draw) and the histories, or None."""
    if extras is None or generator is None:
        return None
    ids = dropout_rows(extras.ids, generator, extras.dropout, extras.unknown_row)
    return ids, extras.history


def train_seed(
    data: tuple[Prepared, Queries], shape: ModelShape, settings: DcnTraining,
    run: tuple[int, int, torch.device], extras: TrainExtras | None = None,
) -> Trained:  # fmt: skip
    """Train one seed for `epochs` epochs of the configured schedule (see the docstring).

    Args:
        data: The prepared training rows and their queries.
        shape: The model's shape.
        settings: The training settings (the schedule spans settings.epochs).
        run: (the seed, the epochs to train, the device).
        extras: Phase B's inputs (the item ID, the histories, the dropout), or None.

    Raises:
        ValueError: If the shape and the extras disagree on the item ID.
    """
    seed, epochs, device = run
    if (shape.extras is None) != (extras is None):
        raise ValueError("a model with the item ID needs its rows, and only such a model")
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    dropout = None if extras is None else np.random.default_rng([seed, extras.stream])
    reset_gpu_peak(device)
    model = shape.build().to(device)
    model.train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                  weight_decay=settings.weight_decay)  # fmt: skip
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=settings.epochs)
    trained = Trained()
    for _ in range(epochs):
        started = time.perf_counter()
        trained.rates.append(float(optimiser.param_groups[0]["lr"]))
        loss, trained.batches = train_epoch(model, optimiser, data, (generator, settings, device),
                                            epoch_extras(extras, dropout))  # fmt: skip
        scheduler.step()
        synchronize(device)
        trained.seconds.append(time.perf_counter() - started)
        trained.losses.append(loss)
        trained.snapshots.append({key: value.detach().cpu().clone()
                                  for key, value in model.state_dict().items()})  # fmt: skip
    trained.gpu_peak_gb = gpu_peak_memory_gb(device)
    return trained
