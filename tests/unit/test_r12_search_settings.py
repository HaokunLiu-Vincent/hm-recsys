"""The options and rules of the search of R12 (hmrec.r12_search.settings; v2-s2-m2)."""

from dataclasses import replace

import pytest

from hmrec.paths import get_paths
from hmrec.r12_search.settings import (
    base_trainings,
    check_settings,
    default_name,
    find_training,
    find_update,
    load_r12_search_settings,
    training_config,
    training_name,
    update_config,
    update_options,
)

SETTINGS = load_r12_search_settings(get_paths().r12_search_config_file)


def test_the_committed_settings() -> None:
    assert SETTINGS.folds == ("D1", "D2", "D3", "D4")
    assert SETTINGS.ladder == (50, 100, 150, 200, 250, 300, 350, 400)
    assert SETTINGS.alone_positions() == (1, 3, 5, 7)
    assert (SETTINGS.r6_quota, SETTINGS.r6_file) == (500, "r6_twotower.v2")
    assert SETTINGS.epochs == 5 and SETTINGS.reference_epoch == 5
    assert default_name(SETTINGS) == "sasrec_id_h20"
    assert (SETTINGS.base_rule.min_relative, SETTINGS.base_rule.min_weeks) == (0.01, 3)
    assert (SETTINGS.update_rule.min_relative, SETTINGS.update_rule.min_weeks) == (0.01, 2)
    assert SETTINGS.update_folds == ("D2", "D3", "D4")


def test_the_trainings_of_part_b() -> None:
    trainings = base_trainings(SETTINGS)
    assert [(item.name, item.role, item.seed) for item in trainings] == [
        ("sasrec_id_h20", "default", 42),
        ("sasrec_id_h50", "option", 42),
        ("sasrec_mm_h20", "option", 42),
        ("sasrec_mm_h50", "option", 42),
        ("gru4rec_mm_h20", "option", 42),
        ("gru4rec_mm_h50", "option", 42),
        ("sasrec_id_h20_seed43", "margin", 43),
        ("sasrec_id_h20_seed44", "margin", 44),
    ]
    config = training_config(SETTINGS, find_training(SETTINGS, "gru4rec_mm_h50"))
    # Only the architecture, the history and the seed change from the reference.
    assert (config.architecture, config.history_length, config.training.seed) == (
        "gru4rec_mm",
        50,
        42,
    )
    assert config.model == SETTINGS.reference.model and config.chain == SETTINGS.reference.chain
    assert (
        training_config(SETTINGS, find_training(SETTINGS, "sasrec_id_h20_seed44")).training.seed
        == 44
    )
    with pytest.raises(ValueError, match="not a training"):
        find_training(SETTINGS, "bert4rec_h20")
    with pytest.raises(ValueError, match="a-z"):
        training_name("SASRec", 20)


def test_the_updates_of_part_c() -> None:
    options = update_options(SETTINGS)
    assert [
        (item.name, item.role, item.learning_rate, item.epochs, item.seed) for item in options
    ] == [
        ("lr1e-4_e2", "default", 0.0001, 2, 42),
        ("lr1e-4_e1", "update_option", 0.0001, 1, 42),
        ("lr3e-4_e2", "update_option", 0.0003, 2, 42),
        ("lr3e-4_e1", "update_option", 0.0003, 1, 42),
        ("lr1e-4_e2_seed43", "update_margin", 0.0001, 2, 43),
        ("lr1e-4_e2_seed44", "update_margin", 0.0001, 2, 44),
    ]
    base = training_config(SETTINGS, find_training(SETTINGS, "sasrec_mm_h50"))
    config = update_config(base, find_update(SETTINGS, "lr3e-4_e1"))
    assert (config.training.fine_tune_learning_rate, config.chain.e_update) == (0.0003, 1)
    assert config.chain.replay == 0.5 and config.chain.seed == 42
    assert config.training.seed == base.training.seed and config.history_length == 50


def test_settings_that_contradict_each_other_are_refused() -> None:
    with pytest.raises(ValueError, match="default"):
        check_settings(replace(SETTINGS, default=("sasrec_id", 30)))
    with pytest.raises(ValueError, match="reference_epoch"):
        check_settings(replace(SETTINGS, reference_epoch=6))
    with pytest.raises(ValueError, match="must follow"):
        check_settings(replace(SETTINGS, update_folds=("D1", "D2", "D3")))
    with pytest.raises(ValueError, match="replay"):
        check_settings(replace(SETTINGS, update_replay=0.25))
    with pytest.raises(ValueError, match="deeper"):
        check_settings(replace(SETTINGS, r6_quota=300))
    with pytest.raises(ValueError, match="ladder"):
        check_settings(replace(SETTINGS, alone_at=(125,)))
