"""The settings of R12, the sequential channel (v2-s2-m2; docs/proposal.md §5.5).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3): the dataclasses of its
src/hmrec/config.py (R12ModelConfig, R12TrainingConfig, R12ChainConfig,
R12SequentialConfig) and the values of its configs/recall/r12_sequential.yaml. v1's
hmrec.config is not edited: R12's settings live here, and the search reads them from the
`reference` block of configs/v2/r12_search.yaml.

What the reference's configuration held and this one does not:

    quota, checkpoint_mode     the search decides them: every file is written at the
                               maximum cutoff (400), and the weeks a model predicts are
                               the search's (the base, or the chain of weekly updates)
    inference_device,          the device is the v2 runtime's (the T4 for training and
    training.device            vectors; scoring runs on the CPU, by the torch path)
    base_window.end_anchor     the base window ends at D1's anchor, read from the fold
                               manifest: [D1 - base_window_days, D1)

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

from hmrec.config import check_keys

R12_CHANNEL = "r12_sequential"  # the channel's name: its files and its output column
SASREC_ID = "sasrec_id"  # SASRec over the article ID and category fields
SASREC_MM = "sasrec_mm"  # SASRec with the masked CLIP and MiniLM projections added
GRU4REC_MM = "gru4rec_mm"  # GRU4Rec with them
ARCHITECTURES = (SASREC_ID, SASREC_MM, GRU4REC_MM)
CONTENT_ARCHITECTURES = (SASREC_MM, GRU4REC_MM)


@dataclass(frozen=True)
class R12ModelConfig:
    """Widths of the item tower and the sequence encoder.

    Attributes:
        output_dim: Width of the unit vectors of customers and articles (128).
        num_layers: Transformer layers of SASRec (2).
        num_heads: Attention heads of SASRec (4); output_dim is a multiple of it.
        ffn_dim: The feed-forward width of SASRec and the hidden width of the item MLP (256).
        dropout: Dropout of the Transformer layers during training (0.1).
        article_embedding_dim, product_code_embedding_dim: ID embedding widths (64, 32).
        category_embedding_dim: Width of an embedded category field (16).
        one_hot_max_cardinality: A category field with at most this many codes is one-hot.
        image_projection_dim, text_projection_dim: The masked content projections (128).
        embedding_init_std: Std of the normal init of embeddings and positions (0.02).
    """

    output_dim: int
    num_layers: int
    num_heads: int
    ffn_dim: int
    dropout: float
    article_embedding_dim: int
    product_code_embedding_dim: int
    category_embedding_dim: int
    one_hot_max_cardinality: int
    image_projection_dim: int
    text_projection_dim: int
    embedding_init_std: float


@dataclass(frozen=True)
class R12TrainingConfig:
    """The optimiser and the sampled softmax.

    Attributes:
        batch_size: Training targets per step (1,024).
        temperature: tau of the multi-positive LogQ softmax of R6 (0.05).
        learning_rate: Adam's constant learning rate of the base (1e-3).
        fine_tune_learning_rate: Adam's learning rate of a weekly update (1e-4).
        weight_decay: Adam's weight decay (0).
        epochs: The base's planned epochs (5); a checkpoint is saved after each.
        seed: The base's seed: initial weights, dropout and the order of the samples.
    """

    batch_size: int
    temperature: float
    learning_rate: float
    fine_tune_learning_rate: float
    weight_decay: float
    epochs: int
    seed: int


@dataclass(frozen=True)
class R12ChainConfig:
    """One weekly update.

    Attributes:
        week_days: Length of the week an update trains on (7).
        replay_window_days: The weeks before it that replay rows are drawn from (28).
        e_update: Epochs of an update (2).
        replay: Share of replay rows in an update's rows (0.5: as many as new rows).
        seed: The update seed: the replay draw, the order of the rows and dropout.
    """

    week_days: int
    replay_window_days: int
    e_update: int
    replay: float
    seed: int


@dataclass(frozen=True)
class R12Config:
    """One R12 model: its architecture, history, base window, update, sizes and training.

    Attributes:
        architecture: One of ARCHITECTURES.
        history_length: L, the most purchases a sequence holds (20 or 50).
        base_window_days: The base trains on the targets of [D1 - this, D1) (182).
        chain: The weekly update.
        model: Widths.
        training: The optimiser.
    """

    architecture: str
    history_length: int
    base_window_days: int
    chain: R12ChainConfig
    model: R12ModelConfig
    training: R12TrainingConfig


def _section(raw: Mapping[str, Any], key: str, kind: type, where: str) -> Any:
    """One block of the mapping as the dataclass `kind`, every key required and checked."""
    block = raw[key]
    names = [item.name for item in fields(kind)]
    check_keys(block, set(names), f"{where}.{key}")
    return kind(**{name: block[name] for name in names})


def _require_positive(values: Mapping[str, float], where: str) -> None:
    """Fail on a value that is not > 0."""
    for name, value in values.items():
        if not value > 0:
            raise ValueError(f"{where}: {name} must be > 0, got {value}")


def check_r12_config(config: R12Config, where: str) -> None:
    """Fail on a setting the model or the update cannot run with.

    Raises:
        ValueError: On an unknown architecture, a non-positive size, a width that the
            heads do not divide, a dropout or replay outside [0, 1), or a week that is
            not 7 days.
    """
    if config.architecture not in ARCHITECTURES:
        raise ValueError(f"{where}: architecture {config.architecture!r} not in {ARCHITECTURES}")
    model, training, chain = config.model, config.training, config.chain
    sizes = {item.name: getattr(model, item.name) for item in fields(model)}
    sizes.pop("dropout")
    _require_positive(sizes, f"{where}.model")
    _require_positive(
        {
            "history_length": config.history_length,
            "base_window_days": config.base_window_days,
            "batch_size": training.batch_size,
            "temperature": training.temperature,
            "learning_rate": training.learning_rate,
            "fine_tune_learning_rate": training.fine_tune_learning_rate,
            "epochs": training.epochs,
            "replay_window_days": chain.replay_window_days,
            "e_update": chain.e_update,
        },
        where,
    )
    if model.output_dim % model.num_heads:
        raise ValueError(f"{where}: output_dim must be a multiple of num_heads")
    if not 0 <= model.dropout < 1 or not 0 <= chain.replay < 1:
        raise ValueError(f"{where}: dropout and replay must be in [0, 1)")
    if chain.week_days != 7:
        raise ValueError(f"{where}: an update trains on one week of 7 days")


def parse_r12_config(raw: Mapping[str, Any], where: str) -> R12Config:
    """An R12Config from a mapping with every key (the `reference` block of the search).

    Raises:
        ValueError: On a missing or unknown key, or a setting check_r12_config refuses.
    """
    check_keys(raw, {item.name for item in fields(R12Config)}, where)
    config = R12Config(
        architecture=str(raw["architecture"]),
        history_length=int(raw["history_length"]),
        base_window_days=int(raw["base_window_days"]),
        chain=_section(raw, "chain", R12ChainConfig, where),
        model=_section(raw, "model", R12ModelConfig, where),
        training=_section(raw, "training", R12TrainingConfig, where),
    )
    check_r12_config(config, where)
    return config


def with_base(config: R12Config, architecture: str, history_length: int, seed: int) -> R12Config:
    """The configuration of one base training: another architecture, history and seed.

    Raises:
        ValueError: If the result is not a valid configuration.
    """
    changed = replace(
        config,
        architecture=architecture,
        history_length=history_length,
        training=replace(config.training, seed=seed),
    )
    check_r12_config(changed, "base training")
    return changed


def with_update(config: R12Config, learning_rate: float, epochs: int, seed: int) -> R12Config:
    """The base's configuration with one weekly-update setting (replay unchanged)."""
    changed = replace(
        config,
        chain=replace(config.chain, e_update=epochs, seed=seed),
        training=replace(config.training, fine_tune_learning_rate=learning_rate),
    )
    check_r12_config(changed, "weekly update")
    return changed
