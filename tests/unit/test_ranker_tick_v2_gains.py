"""The score columns' shares of a model's gain (v2-s6-m3, part D.4; hmrec.tick_v2.gains).

A tiny model whose label depends on seq_dot alone: every split is on it, so its share is 1 and the
other columns' is 0. (LightGBM side: this file's prefix, tests/conftest.py.)
"""

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pytest

from hmrec.tick_v2.gains import gain_shares

COLUMNS = ["seq_dot", "tt_dot", "noise"]


def write_model(folder: Path, both: bool) -> Path:
    """A model of 4 trees over 200 rows; its label is seq_dot > 0, or a sum of two columns."""
    values = np.random.default_rng(7).normal(size=(200, 3)).astype(np.float32)
    label = values[:, 0] + values[:, 1] if both else (values[:, 0] > 0).astype(np.float64)
    data = lgb.Dataset(values, label=label, feature_name=COLUMNS)
    settings = {"objective": "regression", "num_leaves": 4, "min_data_in_leaf": 5, "seed": 1,
                "num_threads": 1, "verbosity": -1}  # fmt: skip
    booster = lgb.train(settings, data, num_boost_round=4)
    path = folder / "model.txt"
    booster.save_model(str(path))
    return path


def split_gains(node: dict[str, Any]) -> list[tuple[int, float]]:
    """(the feature's position, the gain) of every split below a node of a dumped tree."""
    if "split_feature" not in node:
        return []
    below = [*split_gains(node["left_child"]), *split_gains(node["right_child"])]
    return [(int(node["split_feature"]), float(node["split_gain"])), *below]


def test_a_column_that_makes_every_split_has_the_whole_gain(tmp_path: Path) -> None:
    shares = gain_shares(write_model(tmp_path, both=False), 1, COLUMNS)
    assert shares == {"seq_dot": 1.0, "tt_dot": 0.0, "noise": 0.0}


def test_the_shares_are_of_the_first_trees(tmp_path: Path) -> None:
    path = write_model(tmp_path, both=True)
    one, four = gain_shares(path, 1, COLUMNS), gain_shares(path, 4, COLUMNS)
    assert sum(one.values()) == pytest.approx(1.0) and sum(four.values()) == pytest.approx(1.0)
    # The gains of the first tree alone, split by split, from the model's own structure.
    document = lgb.Booster(model_file=str(path)).dump_model(num_iteration=1)
    gains = split_gains(document["tree_info"][0]["tree_structure"])
    own = sum(gain for feature, gain in gains if COLUMNS[feature] == "seq_dot")
    assert len(gains) == 3  # 4 leaves
    assert one["seq_dot"] == pytest.approx(own / sum(gain for _, gain in gains), rel=1e-4)


def test_a_model_that_cannot_be_read_so_is_refused(tmp_path: Path) -> None:
    path = write_model(tmp_path, both=True)
    with pytest.raises(ValueError, match="has 4 trees, not 5"):
        gain_shares(path, 5, COLUMNS)
    with pytest.raises(ValueError, match="does not read"):
        gain_shares(path, 4, ["wals_dot"])
