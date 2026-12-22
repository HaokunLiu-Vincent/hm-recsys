"""Each score column's share of a ranker's gain, from its model file (v2-s6-m3, part D.4).

The gain of a column is the total reduction of the loss of the splits on it, over the trees the lock
serves (the pre-ranker's 50, S2-f1's first 600). It is recorded, never judged: a source whose share
falls is one the ranker has stopped using.

This module loads lightgbm and never torch (AGENTS.md §5). It reads no data and no label.
"""

from collections.abc import Sequence
from pathlib import Path

import lightgbm as lgb


def gain_shares(model_file: Path, trees: int, columns: Sequence[str]) -> dict[str, float]:
    """Column -> its share of the total gain of the model's first `trees` trees.

    Raises:
        ValueError: If the model has fewer trees, does not read a column, or has no gain at all.
    """
    booster = lgb.Booster(model_file=str(model_file))
    if booster.num_trees() < trees:
        raise ValueError(f"{model_file.name} has {booster.num_trees()} trees, not {trees}")
    names = booster.feature_name()
    missing = [column for column in columns if column not in names]
    if missing:
        raise ValueError(f"{model_file.name} does not read {missing}")
    gains = booster.feature_importance("gain", iteration=trees)
    total = float(gains.sum())
    if total <= 0:
        raise ValueError(f"{model_file.name}: its first {trees} trees have no gain")
    return {column: float(gains[names.index(column)]) / total for column in columns}
