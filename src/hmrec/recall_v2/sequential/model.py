"""The R12 model: unit item vectors and a chronological sequence encoder (v2-s2-m2).

docs/proposal.md §5.5. Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/sequential/model.py, and the method encode_history_and_targets it added to
v1's ItemTower).

    item tower   sasrec_mm, gru4rec_mm: v1's R6 ItemTower as it is, by import (masked CLIP
                 and MiniLM projections, the article ID, the product code and six category
                 fields through v1's CategoryEncoder, then Linear -> ReLU -> Linear to 128,
                 L2-normalised). sasrec_id: the same without the two projections
                 (IdItemTower). The reference switched them off with a flag it added to
                 v1's ItemTower; v1's code is not edited here, so the ID-only tower is a
                 class of its own, built from v1's CategoryEncoder.
    sequence     a customer's distinct earlier purchases, oldest first, at most L, each
                 through the item tower. SASRec adds learned positions and runs two pre-LN
                 Transformer layers that mask later positions and padding; GRU4Rec runs one
                 GRU layer. The state at the last valid position, L2-normalised, is the
                 customer's vector. No customer field enters the model.

A customer's score of an article is the dot product of two unit vectors: their cosine.
Torch side.
"""

from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from hmrec.config import TwoTowerModelConfig
from hmrec.recall.twotower.data import CategoryCodes, DeviceItemFeatures
from hmrec.recall.twotower.model import (
    BatchEncoding,
    CategoryEncoder,
    ItemTower,
    scatter_history,
)
from hmrec.recall_v2.sequential.settings import ARCHITECTURES, SASREC_ID, R12Config


def item_tower_config(config: R12Config) -> TwoTowerModelConfig:
    """R12's widths as v1's TwoTowerModelConfig (the item MLP's hidden width is ffn_dim)."""
    settings = config.model
    return TwoTowerModelConfig(
        output_dim=settings.output_dim,
        image_projection_dim=settings.image_projection_dim,
        text_projection_dim=settings.text_projection_dim,
        article_embedding_dim=settings.article_embedding_dim,
        product_code_embedding_dim=settings.product_code_embedding_dim,
        category_embedding_dim=settings.category_embedding_dim,
        one_hot_max_cardinality=settings.one_hot_max_cardinality,
        hidden_dim=settings.ffn_dim,
        embedding_init_std=settings.embedding_init_std,
    )


class IdItemTower(nn.Module):
    """Article -> unit vector from its IDs and category fields only (sasrec_id).

    The reference's ItemTower with use_content=False: the article ID embedding (64,
    padding row n_articles, initialised to 0), the product code embedding (32, padding 0,
    initialised to 0), the six category fields through v1's CategoryEncoder (one-hot up
    to one_hot_max_cardinality codes, else an embedding of 16), then
    Linear(concat -> hidden) -> ReLU -> Linear(hidden -> output) and L2-normalisation.
    The layers are built in the reference's order, so a seed gives its initial weights.
    """

    def __init__(
        self, n_articles: int, article_codes: CategoryCodes, config: TwoTowerModelConfig
    ) -> None:
        """Build the layers (article_codes column 0 must be product_code)."""
        super().__init__()
        if article_codes.columns[0] != "product_code":
            raise ValueError(f"code column 0 must be product_code, got {article_codes.columns}")
        cardinalities = article_codes.cardinalities
        self.article_embedding = nn.Embedding(
            n_articles + 1, config.article_embedding_dim, padding_idx=n_articles
        )
        self.product_code_embedding = nn.Embedding(
            cardinalities[0], config.product_code_embedding_dim, padding_idx=0
        )
        # Zero init, as in v1's ItemTower: an unseen article keeps a zero ID part.
        nn.init.zeros_(self.article_embedding.weight)
        nn.init.zeros_(self.product_code_embedding.weight)
        encoders = [
            CategoryEncoder(
                size,
                config.one_hot_max_cardinality,
                config.category_embedding_dim,
                config.embedding_init_std,
            )
            for size in cardinalities[1:]
        ]
        self.category_encoders = nn.ModuleList(encoders)
        concat_dim = (
            config.article_embedding_dim
            + config.product_code_embedding_dim
            + sum(encoder.output_dim for encoder in encoders)
        )
        self.mlp = nn.Sequential(
            nn.Linear(concat_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.output_dim),
        )

    def forward(self, article_idx: torch.Tensor, features: DeviceItemFeatures) -> torch.Tensor:
        """int64 article_idx [N] -> float32 [N, output_dim], L2-normalised."""
        codes = features.codes[article_idx].long()
        parts = [self.article_embedding(article_idx), self.product_code_embedding(codes[:, 0])]
        for column, encoder in enumerate(self.category_encoders, start=1):
            parts.append(encoder(codes[:, column]))
        return functional.normalize(self.mlp(torch.cat(parts, dim=-1)), dim=-1)


def build_item_tower(
    config: R12Config,
    n_articles: int,
    image_dim: int,
    text_dim: int,
    article_codes: CategoryCodes,
) -> nn.Module:
    """v1's ItemTower for the content architectures, IdItemTower for sasrec_id."""
    tower_config = item_tower_config(config)
    if config.architecture == SASREC_ID:
        return IdItemTower(n_articles, article_codes, tower_config)
    return ItemTower(n_articles, image_dim, text_dim, article_codes, tower_config)


def encode_history_and_targets(
    item_tower: nn.Module,
    history: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    features: DeviceItemFeatures,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode every distinct article of a batch once, for the history slots and the targets.

    The reference's ItemTower.encode_history_and_targets, as a function (v1's ItemTower
    is not edited). v1's TwoTowerModel.encode_batch does the same inside one method.

    Args:
        item_tower: The model's item tower.
        history: int64 [B, L] article_idx, padding where mask is False.
        mask: bool [B, L], the filled slots.
        targets: int64 [B], the target article of each example.
        features: The item feature table on the device.

    Returns:
        History vectors float32 [B, L, D] (padding slots 0), the vectors of the distinct
        targets [K, D], their article_idx [K], and each example's column in them [B].
    """
    ids, inverse = torch.unique(torch.cat([targets, history[mask]]), return_inverse=True)
    vectors = item_tower(ids, features)
    history_vectors = scatter_history(vectors[inverse[targets.numel() :]], mask, vectors.shape[-1])
    column_rows, target_column = torch.unique(inverse[: targets.numel()], return_inverse=True)
    return history_vectors, vectors[column_rows], ids[column_rows], target_column


class SequentialModel(nn.Module):
    """The item tower and a SASRec or GRU4Rec encoder in one float32 cosine space."""

    def __init__(
        self,
        config: R12Config,
        n_articles: int,
        image_dim: int,
        text_dim: int,
        article_codes: CategoryCodes,
    ) -> None:
        """Build the layers, weights seeded by config.training.seed (on the CPU).

        Args:
            config: The model's configuration.
            n_articles: Real articles; row n_articles of the feature table is padding.
            image_dim: Width of the CLIP vectors (512).
            text_dim: Width of the MiniLM vectors (384).
            article_codes: The code columns of the item table (product_code first).
        """
        super().__init__()
        if config.architecture not in ARCHITECTURES:
            raise ValueError(f"unknown R12 architecture {config.architecture!r}")
        torch.manual_seed(config.training.seed)
        self.config = config
        settings = config.model
        self.output_dim = dim = settings.output_dim
        self.item_tower = build_item_tower(config, n_articles, image_dim, text_dim, article_codes)
        self.gru: nn.GRU | None = None
        self.positions: nn.Embedding | None = None
        self.layers = nn.ModuleList()
        if config.architecture == "gru4rec_mm":
            self.gru = nn.GRU(dim, dim, batch_first=True)
            return
        self.positions = nn.Embedding(config.history_length, dim)
        nn.init.normal_(self.positions.weight, std=settings.embedding_init_std)
        for _ in range(settings.num_layers):
            self.layers.append(
                nn.TransformerEncoderLayer(
                    dim,
                    settings.num_heads,
                    settings.ffn_dim,
                    settings.dropout,
                    batch_first=True,
                    norm_first=True,
                )
            )

    def encode_sequence(
        self, history_vectors: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """float32 [B, L, D] history vectors -> unit vectors [B, D] at the last valid position.

        The valid slots are moved to the front in their order, so where the padding sits
        changes neither the position ids nor the GRU's state. SASRec masks later positions
        and padding keys in every layer. An empty history gives the zero vector; such a
        customer gets no vector row and no candidates.
        """
        slots = torch.arange(valid_mask.shape[1], device=valid_mask.device)
        length = valid_mask.long().sum(dim=1)
        # Every sort key is unique (padding keys are pushed past every valid slot), so the
        # valid slots keep their order whether the padding is on the left or the right.
        order = (slots + (~valid_mask).long() * slots.numel()).argsort(dim=1)
        rows = torch.arange(length.shape[0], device=valid_mask.device)
        states = history_vectors[rows[:, None], order]
        if self.gru is not None:
            states, _ = self.gru(states)
        else:
            if self.positions is None:
                raise RuntimeError("a SASRec model has position embeddings")
            states = states + self.positions(slots)
            future = slots[None, :] > slots[:, None]
            # An all-padding row still needs one key to attend to; its output is set to
            # 0 below, and a row never attends to another row.
            padding = slots >= length.clamp_min(1)[:, None]
            for layer in self.layers:
                states = layer(states, src_mask=future, src_key_padding_mask=padding)
        last = states[rows, (length - 1).clamp_min(0)]
        return functional.normalize(last, dim=-1) * (length > 0)[:, None]

    def encode_batch(
        self,
        history: torch.Tensor,
        valid_mask: torch.Tensor,
        target_article_idx: torch.Tensor,
        features: DeviceItemFeatures,
    ) -> BatchEncoding:
        """Encode the sequences and the distinct targets for R6's multi-positive LogQ loss.

        Each distinct target is one softmax column; the loss masks the other positives of
        the same (customer, day) group before the cross-entropy.
        """
        states, columns, ids, target_columns = encode_history_and_targets(
            self.item_tower, history, valid_mask, target_article_idx, features
        )
        return BatchEncoding(self.encode_sequence(states, valid_mask), columns, ids, target_columns)


def model_identity(
    config: R12Config, n_articles: int, article_codes: CategoryCodes
) -> dict[str, Any]:
    """What a checkpoint's weights mean besides their shapes: the model and the article codes.

    Stored with every checkpoint and compared before its weights are loaded.
    """
    return {
        "architecture": config.architecture,
        "history_length": config.history_length,
        "n_articles": n_articles,
        "article_code_columns": list(article_codes.columns),
        "article_vocabularies": {
            column: list(values) for column, values in article_codes.vocabularies.items()
        },
    }
