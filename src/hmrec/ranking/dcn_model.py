"""The DCNv2 ranker (v2-s4-m2; docs/proposal.md §5.12; torch side).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/neural_ranker/model.py: DCNv2Ranker, _CrossLayer), with x_0 the input
[z_1..z_V, m_1..m_V, e_1..e_C] (the standardised values, their missing flags, one embedding per
category column; hmrec.preranking.cold_timing.transform):

    cross layer l   x_{l+1} = LayerNorm(x_l + x_0 * (U_l (V_l x_l) + b_l))
                    V_l: width -> rank without bias, U_l: rank -> width with bias b_l
    deep branch     [Linear, LayerNorm, SiLU, Dropout] to each width of deep_dims, from x_0
    output          one logit per row: Linear over the concatenation [x_L, deep(x_0)]

Departures from the reference: the numbers of value and category columns come from the inputs
(the reference fixed its 86 Heavy columns), and the settings are hmrec.ranking.dcn_settings.

Phase B's options (configs/v2/ranking_dcnv2_search.yaml; docs/proposal.md §5.12), none of which
changes the model above when it is not set:

    no cross layer  (A1, cross_layers 0) the output reads the deep branch alone:
                    s = w . deep(x_0) + b
    the item ID     (A2) a table E of K + 2 rows of width d (row 0 the padding: zero, never
                    trained); the candidate's row e_c = E[row(article)] is added to x_0
    the attention   (A3, with the ID) over the customer's last L purchases h_1..h_L (their rows
                    of the same table, 0 for an empty slot), with W_q, W_k two d x d matrices:
                        q = W_q e_c,  k_j = W_k E[h_j],  v_j = E[h_j]
                        a_j = softmax over the filled slots of q . k_j / sqrt(d), 0 elsewhere
                        u = sum_j a_j v_j  (0 without a purchase),  f = 1 without a purchase
                    [u, f] is added to x_0. A masked slot's score is set to -1e9 before the
                    softmax and its weight multiplied by 0, so a customer without any purchase
                    gets u = 0 exactly and no NaN

The input width is 2V + C x embedding_dim, + d with the ID, + d + 1 with the attention.

Torch side; no lightgbm.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from hmrec.ranking.dcn_settings import DcnModel

PADDING_ROW = 0
MASKED_SCORE = -1e9


@dataclass(frozen=True)
class ModelExtras:
    """Phase B's additions to the model (see the module docstring).

    Attributes:
        id_rows: The rows of the item ID's table: K + 2.
        id_width: d, the width of a row.
        attention: True to add the attention over the history (needs the table).
    """

    id_rows: int
    id_width: int
    attention: bool


class CrossLayer(nn.Module):
    """One low-rank cross layer (see the module docstring)."""

    def __init__(self, width: int, rank: int) -> None:
        """Build V (width -> rank, no bias), U (rank -> width) and the LayerNorm."""
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, initial: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """float32 [B, width]: LayerNorm(x_l + x_0 * U(V x_l))."""
        return self.norm(current + initial * self.up(self.down(current)))


class HistoryAttention(nn.Module):
    """One head of scaled dot-product attention of the candidate over its customer's purchases."""

    def __init__(self, width: int) -> None:
        """Build W_q and W_k (width x width, no bias)."""
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.scale = 1.0 / math.sqrt(width)

    def forward(
        self, candidate: torch.Tensor, purchases: torch.Tensor, filled: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(u [B, d], f [B, 1]) from e_c [B, d], E[h] [B, L, d] and filled (bool [B, L])."""
        query = self.query(candidate)
        keys = self.key(purchases)
        scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) * self.scale
        scores = scores.masked_fill(~filled, MASKED_SCORE)
        weights = torch.softmax(scores, dim=1) * filled.to(scores.dtype)
        summary = torch.bmm(weights.unsqueeze(1), purchases).squeeze(1)
        without = (~filled.any(dim=1)).to(summary.dtype).unsqueeze(1)
        return summary, without


class Dcnv2(nn.Module):
    """The DCNv2 ranker: cross layers and a parallel deep branch over the same input."""

    def __init__(
        self, value_columns: int, cardinalities: tuple[int, ...], embedding_dim: int,
        settings: DcnModel, extras: ModelExtras | None = None,
    ) -> None:  # fmt: skip
        """Build the embeddings, the cross layers, the deep branch and the output.

        Args:
            value_columns: V, the numeric columns (each with a missing flag: 2V inputs).
            cardinalities: Rows of each category embedding, row 0 (padding) included.
            embedding_dim: The width of each embedding.
            settings: The cross layers and rank, the deep widths and the dropout.
            extras: Phase B's item ID table and attention (None: phase A's model).

        Raises:
            ValueError: If there is no value column or no category column, a table is empty, or
                the attention comes without the ID.
        """
        super().__init__()
        if value_columns <= 0 or not cardinalities or min(cardinalities) <= 0:
            raise ValueError("DCNv2 needs value columns and non-empty category tables")
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, embedding_dim, padding_idx=0) for size in cardinalities
        )
        width = 2 * value_columns + len(cardinalities) * embedding_dim
        self.item_table: nn.Embedding | None = None
        self.history_attention: HistoryAttention | None = None
        if extras is not None:
            if extras.id_rows <= 2 or extras.id_width <= 0:
                raise ValueError("the item ID's table needs at least one article and a width")
            self.item_table = nn.Embedding(extras.id_rows, extras.id_width, padding_idx=PADDING_ROW)
            width += extras.id_width
            if extras.attention:
                self.history_attention = HistoryAttention(extras.id_width)
                width += extras.id_width + 1
        self.width = width
        self.cross = nn.ModuleList(
            CrossLayer(width, settings.cross_rank) for _ in range(settings.cross_layers)
        )
        layers: list[nn.Module] = []
        deep_width = width
        for hidden in settings.deep_dims:
            layers += [nn.Linear(deep_width, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                       nn.Dropout(settings.dropout)]  # fmt: skip
            deep_width = hidden
        self.deep = nn.Sequential(*layers)
        # A1 (no cross layer): the output reads the deep branch alone, with no x_0 term.
        self.output = nn.Linear((width if self.cross else 0) + deep_width, 1)

    @property
    def uses_ids(self) -> bool:
        """True if the model reads the candidate's row of the item ID's table."""
        return self.item_table is not None

    def phase_b_inputs(
        self, ids: torch.Tensor | None, history: torch.Tensor | None
    ) -> list[torch.Tensor]:
        """[e_c] with the ID, [e_c, u, f] with the attention, [] for phase A's model.

        Raises:
            ValueError: If the model needs an input it was not given.
        """
        if self.item_table is None:
            return []
        if ids is None:
            raise ValueError("this model reads the item ID: give it the candidates' rows")
        candidate = self.item_table(ids)
        if self.history_attention is None:
            return [candidate]
        if history is None:
            raise ValueError("this model reads the history: give it the purchases' rows")
        purchases = self.item_table(history)
        summary, without = self.history_attention(candidate, purchases, history != PADDING_ROW)
        return [candidate, summary, without]

    def forward(
        self, numeric: torch.Tensor, categorical: torch.Tensor, ids: torch.Tensor | None = None,
        history: torch.Tensor | None = None,
    ) -> torch.Tensor:  # fmt: skip
        """float32 logits [B] from float32 [B, 2V] values and flags and int64 [B, C] codes.

        With phase B's options also int64 [B] candidate rows and int64 [B, L] purchase rows.
        """
        embedded = [table(categorical[:, i]) for i, table in enumerate(self.embeddings)]
        initial = torch.cat([numeric, *embedded, *self.phase_b_inputs(ids, history)], dim=1)
        deep = self.deep(initial)
        if not self.cross:
            return self.output(deep).squeeze(-1)
        crossed = initial
        for layer in self.cross:
            crossed = layer(initial, crossed)
        return self.output(torch.cat([crossed, deep], dim=1)).squeeze(-1)


def parameter_count(model: nn.Module) -> int:
    """The number of the model's parameters (every tensor of model.parameters())."""
    return int(sum(parameter.numel() for parameter in model.parameters()))
