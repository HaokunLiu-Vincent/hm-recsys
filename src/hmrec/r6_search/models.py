"""The two-tower models of the search of R6: tables, building, loading, vectors (v2-s2-m1).

docs/proposal.md §5.4. v1's model, loss, data and inference code are used by import
(hmrec.recall.twotower); nothing of v1 is edited. What v2 adds is the customer profile as
a parameter: the user tower reads the code columns it is given, so the age bucket alone
gives a profile of 8 one-hot dimensions (user MLP input 128 + 8 = 136), and v1's three
fields give 16 (128 + 16 = 144) as in v1.

A model file is loaded only after its sha256 is checked (hmrec.recall.locked.
load_verified_checkpoint), and only with the article and profile codes it was trained with.

Torch side; no lightgbm.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from hmrec.config import PreprocessConfig, TwoTowerConfig
from hmrec.data.id_maps import CUSTOMER_IDX
from hmrec.data.metadata import scan_processed_parquet
from hmrec.paths import ProjectPaths
from hmrec.recall.base import RecallInputs
from hmrec.recall.locked import load_verified_checkpoint
from hmrec.recall.twotower.data import (
    CategoryCodes,
    ItemFeatureArrays,
    encode_table,
    items_to_device,
    load_item_feature_arrays,
    profiles_to_device,
)
from hmrec.recall.twotower.infer import (
    TwoTowerResources,
    add_other_catalog_articles,
    query_vectors,
)
from hmrec.recall.twotower.model import TwoTowerModel, build_two_tower_model
from hmrec.recall.twotower.train import model_identity
from hmrec.vectors import UserItemVectors


@dataclass(frozen=True)
class ModelTables:
    """The tables a model reads, on the CPU.

    Attributes:
        items: The item feature table (n_articles + 1 rows, padding last).
        profiles: The customer profile codes, int32 [n_customers, n_fields].
        n_articles: Real articles (the padding index).
    """

    items: ItemFeatureArrays
    profiles: CategoryCodes
    n_articles: int


def customer_profiles(customers: pl.DataFrame, columns: tuple[str, ...]) -> CategoryCodes:
    """Profile codes of the given customer fields (0 = missing, 1..K = sorted values).

    v1's build_customer_profiles is this with v1's three fields.
    """
    return encode_table(customers, CUSTOMER_IDX, columns)


def load_model_tables(
    paths: ProjectPaths, preprocess: PreprocessConfig, profile: tuple[str, ...]
) -> ModelTables:
    """Read the customers and articles (after the metadata check) and build the tables."""
    metadata = paths.processed_metadata_file
    customers = scan_processed_parquet(paths.customers_file, metadata, preprocess).collect()
    articles = scan_processed_parquet(paths.articles_file, metadata, preprocess).collect()
    items = load_item_feature_arrays(paths, preprocess, articles)
    return ModelTables(items, customer_profiles(customers, profile), articles.height)


def new_model(
    tables: ModelTables, config: TwoTowerConfig, preprocess: PreprocessConfig
) -> TwoTowerModel:
    """A new model of the configuration, weights seeded by config.training.seed (on the CPU)."""
    return build_two_tower_model(
        tables.n_articles,
        preprocess.embeddings.image_dim,
        preprocess.embeddings.text_dim,
        tables.items.codes,
        tables.profiles,
        config.history_length,
        config.model,
        config.training.seed,
    )


def tables_identity(tables: ModelTables) -> dict[str, Any]:
    """The article and profile vocabularies a checkpoint must have been trained with."""
    return model_identity(tables.n_articles, tables.items.codes, tables.profiles)


def resources_on(
    model: TwoTowerModel, tables: ModelTables, device: torch.device
) -> TwoTowerResources:
    """The model in eval mode and its tables, all on `device`."""
    return TwoTowerResources(
        model=model.to(device).eval(),
        features=items_to_device(tables.items, device),
        profiles=profiles_to_device(tables.profiles, device),
        n_articles=tables.n_articles,
        device=device,
        identity=tables_identity(tables),
    )


def load_checked_model(
    tables: ModelTables,
    config: TwoTowerConfig,
    preprocess: PreprocessConfig,
    checkpoint: Path,
    sha256: str,
    device: torch.device,
) -> TwoTowerResources:
    """A model file loaded after its sha256 and its codes were checked.

    Args:
        tables: The tables of the model's profile.
        config: The configuration it was trained with (layer sizes, history length).
        preprocess: Embedding widths.
        checkpoint: The model file's path.
        sha256: Its recorded sha256.
        device: Where the model and its tables go.

    Raises:
        ValueError: If the sha256 or the codes differ (nothing is loaded then).
    """
    model = new_model(tables, config, preprocess)
    load_verified_checkpoint(model, checkpoint, sha256, tables_identity(tables))
    return resources_on(model, tables, device)


def week_vectors(
    resources: TwoTowerResources,
    config: TwoTowerConfig,
    queries: pl.DataFrame,
    inputs: RecallInputs,
    chunk_size: int,
) -> UserItemVectors:
    """R6's vectors of a week: the query customers, and every article of the catalog.

    The users' histories are their last config.history_length purchases before the
    anchor (hmrec.recall.twotower.infer.query_vectors). Every article is encoded, not only
    A(a), because R7 scores new articles with R6's vectors (docs/proposal.md §5.3).

    Returns:
        Vectors with one row per distinct query customer (float32 [Q, D]) and one per
        catalog article (float32 [n_articles, D]).
    """
    with torch.no_grad():
        vectors = query_vectors(config, resources, queries, inputs, chunk_size)
        return add_other_catalog_articles(vectors, resources, chunk_size)


def vector_counts(vectors: UserItemVectors) -> tuple[int, int]:
    """(users, items) of a set of vectors."""
    return int(np.asarray(vectors.user_customer_idx).size), int(
        np.asarray(vectors.item_article_idx).size
    )
