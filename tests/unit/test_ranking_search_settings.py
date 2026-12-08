"""Tests for hmrec.ranking.search_settings: the committed config of v2-s4-m1's search."""

from dataclasses import replace

import pytest

from hmrec.paths import get_paths
from hmrec.ranking.search_settings import Candidate, RunConfig, load_search_settings

SETTINGS = load_search_settings(get_paths().ranking_search_file)


def test_the_committed_search_loads_with_every_stage() -> None:
    reference = SETTINGS.lightgbm.reference
    assert (reference.learning_rate, reference.max_trees, reference.read_every) == (0.05, 1000, 100)
    assert (reference.num_leaves, reference.min_data_in_leaf, reference.negatives) == (31, 500, 40)
    assert reference.groups == ("f0",) and not reference.zscore and reference.seed == 42
    assert SETTINGS.seeds == (42, 43, 44)
    assert [c.name for c in SETTINGS.stages["S1"].candidates] == ["S1-lr0p1", "S1-lr0p2"]
    assert SETTINGS.stages["S1"].edges["low"].changes["learning_rate"] == 0.025
    assert [c.name for c in SETTINGS.stages["S2"].candidates] == [
        "S2-f1", "S2-f2", "S2-f3", "S2-f123"]  # fmt: skip
    assert SETTINGS.stages["S2b"].candidates[0].changes == {"zscore": True}
    assert SETTINGS.stages["S3"].edges["S3-mdl2000"].changes == {"min_data_in_leaf": 8000}
    assert SETTINGS.stages["S4"].candidates[1].changes == {"negatives": None}
    assert len(SETTINGS.zscore_columns) == 12 and SETTINGS.zscore_suffix == "__zq"
    assert SETTINGS.targets["V3"] == ("F3", "F4", "V1", "V2")
    assert SETTINGS.cap_usd == 15.0


def test_a_candidate_changes_only_its_values() -> None:
    changed = Candidate("S3-leaves63", {"num_leaves": 63}).applied(SETTINGS.lightgbm.reference)
    assert changed == replace(SETTINGS.lightgbm.reference, num_leaves=63)


def test_the_extension_rounds_up_to_the_step() -> None:
    reference = SETTINGS.lightgbm.reference
    assert SETTINGS.extension(reference).max_trees == 1500
    edge = replace(reference, learning_rate=0.4, max_trees=125, read_every=5)
    assert SETTINGS.extension(edge).max_trees == 190
    assert SETTINGS.extension(replace(reference, max_trees=250, read_every=25)).max_trees == 375


def test_a_bad_configuration_is_refused() -> None:
    reference = SETTINGS.lightgbm.reference
    with pytest.raises(ValueError, match="multiple"):
        replace(reference, max_trees=1050)
    with pytest.raises(ValueError, match="groups"):
        replace(reference, groups=("f1",))
    with pytest.raises(ValueError, match="groups"):
        RunConfig(0.05, 100, 10, 31, 500, 40, ("f2", "f0"), False, 42)
