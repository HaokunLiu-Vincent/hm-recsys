"""The models of the search of R6 (hmrec.r6_search.models; v2-s2-m1).

Tiny tables of tests/unit/conftest.py (6 articles; customers with age buckets AGE_18_24,
AGE_25_34, AGE_UNKNOWN, so the age field has 3 values + the missing code = 4 codes) and the
real layer sizes of v1's lock (one-hot up to 20 codes, output 128, hidden 256).
"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_twotower_model import REAL_MODEL

from conftest import TINY_N_ARTICLES, make_tiny_articles, make_tiny_customers, make_tiny_embeddings
from hmrec.config import load_preprocess_config, load_twotower_config
from hmrec.locks import file_sha256
from hmrec.r6_search.models import (
    ModelTables,
    customer_profiles,
    load_checked_model,
    new_model,
    tables_identity,
)
from hmrec.recall.twotower.data import build_item_feature_arrays
from hmrec.recall.twotower.train import save_checkpoint

REPO = Path(__file__).resolve().parents[2]
PREPROCESS = load_preprocess_config(REPO / "configs" / "preprocess.yaml")
TINY_PREPROCESS = replace(
    PREPROCESS, embeddings=replace(PREPROCESS.embeddings, image_dim=4, text_dim=3)
)
CONFIG = replace(
    load_twotower_config(REPO / "configs" / "recall" / "r6_twotower.yaml"), model=REAL_MODEL
)
AGE_ONLY = ("age_bucket",)
V1_PROFILE = ("age_bucket", "club_member_status", "fashion_news_frequency")


def _tables(profile: tuple[str, ...]) -> ModelTables:
    items = build_item_feature_arrays(make_tiny_embeddings(), make_tiny_articles(), 4, 3)
    return ModelTables(items, customer_profiles(make_tiny_customers(), profile), TINY_N_ARTICLES)


def test_the_age_only_profile_is_one_field_of_one_hot_codes() -> None:
    tables = _tables(AGE_ONLY)
    assert tables.profiles.columns == AGE_ONLY and tables.profiles.codes.shape == (4, 1)
    # 3 values + the missing code; sorted values get codes 1..3.
    assert tables.profiles.cardinalities == (4,)
    model = new_model(tables, CONFIG, TINY_PREPROCESS)
    # The user MLP reads the pooled history (128) and the one-hot age (4): 132 inputs.
    assert model.user_tower.mlp[0].in_features == 128 + 4
    v1 = new_model(_tables(V1_PROFILE), CONFIG, TINY_PREPROCESS)
    # v1's three fields: age 4 + club status 3 + news frequency 3 codes, all one-hot.
    assert v1.user_tower.mlp[0].in_features == 128 + 4 + 3 + 3


def test_output_256_changes_exactly_three_linear_layers() -> None:
    tables = _tables(AGE_ONLY)
    base = new_model(tables, CONFIG, TINY_PREPROCESS)
    wide = new_model(
        tables, replace(CONFIG, model=replace(CONFIG.model, output_dim=256)), TINY_PREPROCESS
    )
    base_shapes = {name: tuple(p.shape) for name, p in base.named_parameters()}
    wide_shapes = {name: tuple(p.shape) for name, p in wide.named_parameters()}
    changed = {name for name in base_shapes if base_shapes[name] != wide_shapes[name]}
    # The last Linear of both towers (256 -> output) and the user tower's first Linear,
    # whose input is the pooled history of item vectors; every other layer is the same.
    assert changed == {
        "item_tower.mlp.2.weight",
        "item_tower.mlp.2.bias",
        "user_tower.mlp.0.weight",
        "user_tower.mlp.2.weight",
        "user_tower.mlp.2.bias",
    }
    assert wide_shapes["user_tower.mlp.0.weight"] == (256, 256 + 4)
    assert wide_shapes["item_tower.mlp.2.weight"] == (256, 256)


def test_a_model_file_is_loaded_only_with_its_sha256_and_its_codes(tmp_path: Path) -> None:
    tables = _tables(AGE_ONLY)
    model = new_model(tables, CONFIG, TINY_PREPROCESS)
    path = tmp_path / "epoch_1.pt"
    save_checkpoint(model, path, {"model_identity": tables_identity(tables)})
    cpu = torch.device("cpu")
    loaded = load_checked_model(tables, CONFIG, TINY_PREPROCESS, path, file_sha256(path), cpu)
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[name], tensor), name
    with pytest.raises(ValueError, match="sha256"):
        load_checked_model(tables, CONFIG, TINY_PREPROCESS, path, "0" * 64, cpu)
    # The same weights cannot be read with another profile's codes.
    with pytest.raises(RuntimeError):
        load_checked_model(
            _tables(V1_PROFILE), CONFIG, TINY_PREPROCESS, path, file_sha256(path), cpu
        )
