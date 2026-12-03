"""The options and rules of the search of R6 (hmrec.r6_search.settings; v2-s2-m1).

Reads the committed configs/v2/r6_search.yaml and v1's lock, so every training below is the
one that will run.
"""

from pathlib import Path

import pytest
import yaml

from hmrec.config import parse_twotower_config
from hmrec.locks import load_twotower_lock
from hmrec.r6_search.settings import (
    BASELINE,
    COMBINATION,
    ROLE_ABLATION,
    ROLE_BASELINE,
    ROLE_COMBINATION,
    ROLE_DEFAULT,
    ROLE_MARGIN,
    ROLE_OPTION,
    ROLE_REPEAT,
    ROLE_UPDATE_MARGIN,
    ROLE_UPDATE_OPTION,
    array_key,
    combination_round,
    combined_changes,
    find_training,
    find_update,
    first_round,
    load_r6_search_settings,
    option_config,
    option_profile,
    update_config,
    update_options,
)

REPO = Path(__file__).resolve().parents[2]
SETTINGS = load_r6_search_settings(REPO / "configs" / "v2" / "r6_search.yaml")
LOCK = parse_twotower_config(
    load_twotower_lock(REPO / "configs" / "locks" / "twotower.lock.yaml").channel.config
)


def test_the_first_round_is_the_baseline_six_options_two_seeds_and_the_ablation() -> None:
    trainings = first_round(SETTINGS)
    assert [(option.name, option.role, option.seed) for option in trainings] == [
        (BASELINE, ROLE_BASELINE, 42),
        ("temperature_003", ROLE_OPTION, 42),
        ("temperature_010", ROLE_OPTION, 42),
        ("output_256", ROLE_OPTION, 42),
        ("batch_2048", ROLE_OPTION, 42),
        ("history_50", ROLE_OPTION, 42),
        ("window_365", ROLE_OPTION, 42),
        ("baseline_seed43", ROLE_MARGIN, 43),
        ("baseline_seed44", ROLE_MARGIN, 44),
        ("v1_profile", ROLE_ABLATION, 42),
    ]


def test_the_baseline_is_v1s_locked_settings_with_the_age_bucket_only() -> None:
    config = option_config(LOCK, find_training(first_round(SETTINGS), BASELINE), "cuda")
    # 182-day window ending at D1's anchor, batch 512, tau 0.05, Adam 1e-3, 6 epochs,
    # history 20, output 128: v1's lock, with only the device set.
    assert config.base_window == LOCK.base_window and config.base_window.window_days == 182
    assert (config.training.batch_size, config.training.temperature) == (512, 0.05)
    assert (config.training.learning_rate, config.training.epochs) == (0.001, 6)
    assert (config.history_length, config.model.output_dim) == (20, 128)
    assert config.training.device == "cuda" and config.training.seed == 42
    assert config.model == LOCK.model
    assert option_profile(SETTINGS, find_training(first_round(SETTINGS), BASELINE)) == (
        "age_bucket",
    )
    assert array_key(config) == "w182_h20"


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("temperature_003", "temperature", 0.03),
        ("temperature_010", "temperature", 0.1),
        ("output_256", "output_dim", 256),
        ("batch_2048", "batch_size", 2048),
        ("history_50", "history_length", 50),
        ("window_365", "window_days", 365),
    ],
)
def test_each_option_changes_one_setting(name: str, field: str, value: float) -> None:
    trainings = first_round(SETTINGS)
    baseline = option_config(LOCK, find_training(trainings, BASELINE), "cpu")
    config = option_config(LOCK, find_training(trainings, name), "cpu")
    found = {
        "temperature": config.training.temperature,
        "output_dim": config.model.output_dim,
        "batch_size": config.training.batch_size,
        "history_length": config.history_length,
        "window_days": config.base_window.window_days,
    }
    assert found[field] == value
    # Everything else is the baseline's.
    rebuilt = {**found, field: None}
    expected = {
        "temperature": baseline.training.temperature,
        "output_dim": baseline.model.output_dim,
        "batch_size": baseline.training.batch_size,
        "history_length": baseline.history_length,
        "window_days": baseline.base_window.window_days,
    }
    assert rebuilt == {**expected, field: None}
    assert config.base_window.end_anchor == baseline.base_window.end_anchor


def test_the_ablation_has_v1s_three_profile_fields_and_seeds_change_only_the_seed() -> None:
    trainings = first_round(SETTINGS)
    ablation = find_training(trainings, "v1_profile")
    assert option_profile(SETTINGS, ablation) == (
        "age_bucket",
        "club_member_status",
        "fashion_news_frequency",
    )
    assert option_config(LOCK, ablation, "cpu") == option_config(
        LOCK, find_training(trainings, BASELINE), "cpu"
    )
    seed43 = option_config(LOCK, find_training(trainings, "baseline_seed43"), "cpu")
    assert seed43.training.seed == 43
    assert {array_key(option_config(LOCK, option, "cpu")) for option in trainings} == {
        "w182_h20",
        "w182_h50",
        "w365_h20",
    }


def test_the_combination_takes_every_qualifier_and_the_higher_of_two_temperatures() -> None:
    qualifiers = [("history_50", 0.11), ("temperature_003", 0.10), ("temperature_010", 0.12)]
    assert combined_changes(SETTINGS, qualifiers) == (
        ("history_length", 50),
        ("temperature", 0.1),
    )
    combination = combination_round(SETTINGS, qualifiers)
    assert [(o.name, o.role, o.seed) for o in combination] == [
        (COMBINATION, ROLE_COMBINATION, 42),
        ("combination_seed43", ROLE_REPEAT, 43),
    ]
    # Fewer than two qualifiers: no combination.
    assert combination_round(SETTINGS, [("history_50", 0.11)]) == []
    with pytest.raises(ValueError, match="not an option"):
        combined_changes(SETTINGS, [("baseline", 0.1)])


def test_the_update_grid_the_default_first_and_its_margin_seeds() -> None:
    options = update_options(SETTINGS)
    assert [(o.name, o.role, o.learning_rate, o.epochs, o.seed) for o in options] == [
        ("lr1e-4_e2", ROLE_DEFAULT, 0.0001, 2, 42),
        ("lr1e-4_e1", ROLE_UPDATE_OPTION, 0.0001, 1, 42),
        ("lr3e-4_e2", ROLE_UPDATE_OPTION, 0.0003, 2, 42),
        ("lr3e-4_e1", ROLE_UPDATE_OPTION, 0.0003, 1, 42),
        ("lr1e-4_e2_seed43", ROLE_UPDATE_MARGIN, 0.0001, 2, 43),
        ("lr1e-4_e2_seed44", ROLE_UPDATE_MARGIN, 0.0001, 2, 44),
    ]
    config = update_config(LOCK, find_update(SETTINGS, "lr3e-4_e1"), SETTINGS.update_replay)
    # v1's chain fields: epochs per week, replay 0.5, the update seed, the learning rate.
    assert (config.e_update, config.replay, config.chain_seed) == (1, 0.5, 42)
    assert config.training.fine_tune_learning_rate == 0.0003
    with pytest.raises(ValueError, match="not an update option"):
        find_update(SETTINGS, "lr1e-3_e2")


def test_the_ladder_rules_and_an_unknown_change(tmp_path: Path) -> None:
    assert SETTINGS.ladder == tuple(range(50, 701, 50))
    assert SETTINGS.alone_positions() == (1, 5, 9, 13)
    assert (SETTINGS.reference_epoch, SETTINGS.qualify_min_weeks) == (4, 3)
    assert (SETTINGS.base_rule.min_relative, SETTINGS.base_rule.min_weeks) == (0.01, 3)
    assert (SETTINGS.update_rule.min_relative, SETTINGS.update_rule.min_weeks) == (0.01, 2)
    assert (SETTINGS.chain_rule.min_relative, SETTINGS.chain_rule.min_weeks) == (0.01, 3)
    raw = yaml.safe_load((REPO / "configs" / "v2" / "r6_search.yaml").read_text())
    raw["base"]["options"]["dropout_01"] = {"dropout": 0.1}
    path = tmp_path / "r6_search.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="unknown change"):
        load_r6_search_settings(path)
