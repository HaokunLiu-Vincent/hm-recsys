"""The COLD-MLP pre-ranker and its loss (v2-s3-m0; docs/proposal.md §5.7; torch side).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/neural_preranker/model.py: ColdMlpPreRanker, _ResidualLayer, ranking_loss), with the
reference's settings (configs/v2/preranking.yaml, timing.cold_mlp):

    inputs   the standardised values and their missing flags [B, 2V], and one 8-dimensional
             embedding per category column [B, 3 x 8] (row 0 of each table: missing or unknown)
    gate     squeeze-excitation over the concatenation: x * sigmoid(W2 relu(W1 x)), the inner
             width the concatenation's width // 4
    layers   residual layers of 128 and 64: Linear, LayerNorm, SiLU, Dropout(0.1), plus the
             input (projected without bias where the widths differ)
    output   one logit per row

    loss = (1 - w) * mean row-wise BCE + w * mean over queries of the softmax cross-entropy
           with a target uniform over the query's positives, w = 0.3

Departures from the reference: the number of value columns and category columns come from the
settings (the reference fixed 34 and 3); the configs are hmrec.preranking.settings.

Torch side; no lightgbm.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from hmrec.preranking.settings import ColdMlpSettings


class ResidualLayer(nn.Module):
    """Linear, LayerNorm, SiLU, Dropout, plus the (projected) input."""

    def __init__(self, inputs: int, outputs: int, dropout: float) -> None:
        """Build the layer from `inputs` to `outputs` features."""
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(inputs, outputs), nn.LayerNorm(outputs), nn.SiLU(), nn.Dropout(dropout)
        )
        self.skip = nn.Identity() if inputs == outputs else nn.Linear(inputs, outputs, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """float32 [B, outputs] from float32 [B, inputs]."""
        return self.hidden(inputs) + self.skip(inputs)


class ColdMlp(nn.Module):
    """The COLD-MLP pre-ranker (see the module docstring)."""

    def __init__(
        self, numeric_width: int, cardinalities: tuple[int, ...], settings: ColdMlpSettings
    ) -> None:
        """Build the embeddings, the gate and the residual layers.

        Args:
            numeric_width: The values and their flags (2 x the value columns).
            cardinalities: Rows of each category embedding, row 0 included.
            settings: The arm's settings.
        """
        super().__init__()
        dim = settings.category_embedding_dim
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, dim, padding_idx=0) for size in cardinalities
        )
        width = numeric_width + len(cardinalities) * dim
        reduced = max(1, width // settings.se_reduction)
        self.gate = nn.Sequential(
            nn.Linear(width, reduced), nn.ReLU(), nn.Linear(reduced, width), nn.Sigmoid()
        )
        layers = []
        for hidden in settings.hidden_dims:
            layers.append(ResidualLayer(width, hidden, settings.dropout))
            width = hidden
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(width, 1)

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        """float32 logits [B] from float32 [B, numeric_width] and int64 [B, C] indices."""
        embedded = [table(categorical[:, i]) for i, table in enumerate(self.embeddings)]
        features = torch.cat([numeric, *embedded], dim=1)
        return self.output(self.hidden(features * self.gate(features))).squeeze(-1)


def bucket_gathers(sizes: np.ndarray) -> list[np.ndarray]:
    """The padded gather indices of the query groups, one int64 [G_b, W_b] per size bucket.

    The groups are padded per power-of-two size bucket; a padded cell points at the reserved
    row sizes.sum() (a logit of -inf with a zero target), so the temporary storage stays O(N),
    as in the reference. They depend only on the sizes, so a training loop can make them once
    for every batch (v2-s3-m1, C0).
    """
    starts = sizes.cumsum() - sizes
    pad = int(sizes.sum())
    buckets = np.frexp(sizes.astype(np.float64))[1]
    gathers = []
    for bucket in np.unique(buckets):
        mask = buckets == bucket
        widths = sizes[mask]
        offsets = np.arange(widths.max())
        gathers.append(np.where(offsets < widths[:, None], starts[mask, None] + offsets, pad))
    return gathers


def softmax_from_gathers(
    logits: torch.Tensor, labels: torch.Tensor, gathers: list[torch.Tensor]
) -> torch.Tensor:
    """Sum over the query groups of logsumexp(group) - mean logit of its positives.

    Args:
        logits: float32 [N].
        labels: float32 [N].
        gathers: bucket_gathers of the batch's sizes, as int64 tensors on the logits' device.
    """
    scores = torch.cat((logits, logits.new_full((1,), -torch.inf)))
    targets = torch.cat((labels, labels.new_zeros(1)))
    total = logits.new_zeros(())
    for gather in gathers:
        group_logits, positives = scores[gather], targets[gather]
        positive_sum = (group_logits.masked_fill(positives == 0, 0) * positives).sum(dim=1)
        total = (
            total
            + (torch.logsumexp(group_logits, dim=1) - positive_sum / positives.sum(dim=1)).sum()
        )
    return total


def group_softmax_loss(
    logits: torch.Tensor, labels: torch.Tensor, sizes: np.ndarray
) -> torch.Tensor:
    """Sum over the query groups of logsumexp(group) - mean logit of its positives.

    The groups are padded per power-of-two size bucket with one reserved row of -inf (zero
    target), so the temporary storage stays O(N), as in the reference (bucket_gathers).
    """
    gathers = [torch.from_numpy(indices).to(logits.device) for indices in bucket_gathers(sizes)]
    return softmax_from_gathers(logits, labels, gathers)


def check_loss_inputs(
    logits: torch.Tensor, labels: torch.Tensor, sizes: np.ndarray, listwise_weight: float
) -> None:
    """Raises ValueError if the shapes or the group sizes do not fit."""
    if (
        logits.ndim != 1 or labels.shape != logits.shape or sizes.size == 0
        or sizes.min() <= 0 or int(sizes.sum()) != logits.numel() or not 0 <= listwise_weight <= 1
    ):  # fmt: skip
        raise ValueError("invalid query-grouped ranking loss inputs")


def ranking_loss(
    logits: torch.Tensor, labels: torch.Tensor, sizes: np.ndarray, listwise_weight: float
) -> torch.Tensor:
    """(1 - w) * mean row BCE + w * mean query softmax cross-entropy (the reference's loss).

    Args:
        logits: float32 [N].
        labels: float32 [N] of 0 and 1; every query holds a positive.
        sizes: int64 [G]: the lengths of the batch's contiguous, complete query groups.
        listwise_weight: w in [0, 1].

    Raises:
        ValueError: If the shapes or the group sizes do not fit.
    """
    check_loss_inputs(logits, labels, sizes, listwise_weight)
    bce = functional.binary_cross_entropy_with_logits(logits, labels)
    if listwise_weight == 0:
        return bce
    listwise = group_softmax_loss(logits, labels, sizes) / sizes.size
    return (1 - listwise_weight) * bce + listwise_weight * listwise


def ranking_loss_from(
    logits: torch.Tensor, labels: torch.Tensor, groups: tuple[int, list[torch.Tensor]],
    listwise_weight: float,
) -> torch.Tensor:  # fmt: skip
    """ranking_loss with the batch's gathers made ahead: the same operations, the same value.

    Args:
        logits: float32 [N].
        labels: float32 [N].
        groups: (the number of query groups G, bucket_gathers of their sizes on the device).
        listwise_weight: w in [0, 1].
    """
    count, gathers = groups
    bce = functional.binary_cross_entropy_with_logits(logits, labels)
    if listwise_weight == 0:
        return bce
    listwise = softmax_from_gathers(logits, labels, gathers) / count
    return (1 - listwise_weight) * bce + listwise_weight * listwise


class LinearModel(nn.Module):
    """The linear baseline (v2-s3-m1): one logit per row, linear in its inputs.

    w . x + b over the values and their missing flags, plus one learned bias per category code
    (an embedding of width 1; row 0 is a missing or unknown code).
    """

    def __init__(self, numeric_width: int, cardinalities: tuple[int, ...]) -> None:
        """Build the weights."""
        super().__init__()
        self.linear = nn.Linear(numeric_width, 1)
        self.biases = nn.ModuleList(nn.Embedding(size, 1, padding_idx=0) for size in cardinalities)

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        """float32 logits [B] from float32 [B, numeric_width] and int64 [B, C] indices."""
        logits = self.linear(numeric).squeeze(-1)
        for i, table in enumerate(self.biases):
            logits = logits + table(categorical[:, i]).squeeze(-1)
        return logits
