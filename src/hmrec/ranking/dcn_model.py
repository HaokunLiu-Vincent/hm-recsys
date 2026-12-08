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

Torch side; no lightgbm.
"""

import torch
from torch import nn

from hmrec.ranking.dcn_settings import DcnModel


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


class Dcnv2(nn.Module):
    """The DCNv2 ranker: cross layers and a parallel deep branch over the same input."""

    def __init__(
        self, value_columns: int, cardinalities: tuple[int, ...], embedding_dim: int,
        settings: DcnModel,
    ) -> None:  # fmt: skip
        """Build the embeddings, the cross layers, the deep branch and the output.

        Args:
            value_columns: V, the numeric columns (each with a missing flag: 2V inputs).
            cardinalities: Rows of each category embedding, row 0 (padding) included.
            embedding_dim: The width of each embedding.
            settings: The cross layers and rank, the deep widths and the dropout.

        Raises:
            ValueError: If there is no value column or no category column, or a table is empty.
        """
        super().__init__()
        if value_columns <= 0 or not cardinalities or min(cardinalities) <= 0:
            raise ValueError("DCNv2 needs value columns and non-empty category tables")
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, embedding_dim, padding_idx=0) for size in cardinalities
        )
        width = 2 * value_columns + len(cardinalities) * embedding_dim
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
        self.output = nn.Linear(width + deep_width, 1)

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        """float32 logits [B] from float32 [B, 2V] values and flags and int64 [B, C] codes."""
        embedded = [table(categorical[:, i]) for i, table in enumerate(self.embeddings)]
        initial = torch.cat([numeric, *embedded], dim=1)
        crossed = initial
        for layer in self.cross:
            crossed = layer(initial, crossed)
        return self.output(torch.cat([crossed, self.deep(initial)], dim=1)).squeeze(-1)


def parameter_count(model: nn.Module) -> int:
    """The number of the model's parameters (every tensor of model.parameters())."""
    return int(sum(parameter.numel() for parameter in model.parameters()))
