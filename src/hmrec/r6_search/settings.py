"""The options and the rules of the search of R6 (v2-s2-m1; docs/proposal.md §5.4).

configs/v2/r6_search.yaml is committed before the first run and never extended after a
result. Every training starts from v1's locked R6 configuration (the TwoTowerConfig of
configs/locks/twotower.lock.yaml) and changes only what its option names:

    temperature     training.temperature (tau of the in-batch softmax)
    output_dim      model.output_dim: the last Linear of both towers (256 -> output_dim) and
                    the first Linear of the user tower ((output_dim + profile) -> 256), whose
                    input is the pooled history of item vectors; nothing else changes
    batch_size      training.batch_size
    history_length  history_length: the user history, and the user tower's position logits
    window_days     base_window.window_days (the window still ends at D1's anchor)
    profile         the customer fields of the user tower: the age bucket alone (every
                    training of v2) or v1's three fields (the ablation)

The training seed sets the weights and the order of the samples; the 1% alarm users are
drawn with alarm_seed for every training (v1 draws them with the training seed, which is
the same for seed 42).

Option names are label values of the jobs (a-z, 0-9, "_", "-").

This module imports neither polars, torch nor lightgbm.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from hmrec.config import TwoTowerConfig

BASELINE = "baseline"
COMBINATION = "combination"
V1_BASE = "v1_base"  # reference: v1's locked base model (epoch 4), predicting D1-D4 alone
V1_CHAIN = "v1_chain"  # reference: v1's R6 files at 700 of v2-s2-m0 (r6_twotower.active)

ROLE_BASELINE = "baseline"
ROLE_OPTION = "option"
ROLE_MARGIN = "margin"
ROLE_ABLATION = "ablation"
ROLE_COMBINATION = "combination"
ROLE_REPEAT = "combination_repeat"
ROLE_DEFAULT = "default"
ROLE_UPDATE_OPTION = "update_option"
ROLE_UPDATE_MARGIN = "update_margin"

TEMPERATURE = "temperature"
OUTPUT_DIM = "output_dim"
BATCH_SIZE = "batch_size"
HISTORY_LENGTH = "history_length"
WINDOW_DAYS = "window_days"
PROFILE = "profile"
CHANGE_KEYS = (TEMPERATURE, OUTPUT_DIM, BATCH_SIZE, HISTORY_LENGTH, WINDOW_DAYS, PROFILE)
V1_PROFILE_NAME = "v1_profile"
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")


@dataclass(frozen=True)
class TrainingOption:
    """One base training of part B.

    Attributes:
        name: The option's name (a folder name and a job label).
        role: baseline, option, margin, ablation, combination or combination_repeat.
        changes: (key, value) pairs that differ from the baseline, sorted by key.
        seed: The training seed (weights and sample order).
    """

    name: str
    role: str
    changes: tuple[tuple[str, Any], ...]
    seed: int

    def value(self, key: str, default: Any) -> Any:
        """The option's value of `key`, or `default` if the option does not change it."""
        return dict(self.changes).get(key, default)


@dataclass(frozen=True)
class UpdateOption:
    """One weekly-update setting of part C (a chain of fine-tunes on D1, D2 and D3).

    Attributes:
        name: The option's name.
        role: default, update_option or update_margin.
        learning_rate: Adam's learning rate of every fine-tune.
        epochs: Fine-tune epochs per week.
        seed: The update seed: the fine-tune shuffles and the replay draws.
    """

    name: str
    role: str
    learning_rate: float
    epochs: int
    seed: int


@dataclass(frozen=True)
class ChooseRule:
    """When a candidate replaces the reference.

    It must beat the reference by more than the margin (absolute, pooled), by at least
    min_relative (relative, pooled), and be higher in at least min_weeks weeks.
    """

    min_relative: float
    min_weeks: int


@dataclass(frozen=True)
class R6SearchSettings:
    """configs/v2/r6_search.yaml (see the file for every field's meaning)."""

    folds: tuple[str, ...]
    ladder_step: int
    ladder_max: int
    alone_at: tuple[int, ...]
    stage2_state: str
    profile: tuple[str, ...]
    v1_profile: tuple[str, ...]
    alarm_seed: int
    base_seed: int
    reference_epoch: int
    margin_seeds: tuple[int, ...]
    options: Mapping[str, Mapping[str, Any]]
    ablation: Mapping[str, Mapping[str, Any]]
    combination_seeds: tuple[int, ...]
    combination_min_options: int
    qualify_min_weeks: int
    base_rule: ChooseRule
    update_folds: tuple[str, ...]
    update_replay: float
    update_seed: int
    update_default: tuple[float, int]
    update_learning_rates: tuple[float, ...]
    update_epochs: tuple[int, ...]
    update_margin_seeds: tuple[int, ...]
    update_rule: ChooseRule
    chain_rule: ChooseRule

    @property
    def ladder(self) -> tuple[int, ...]:
        """The quota ladder: ladder_step, 2 x ladder_step, ..., ladder_max."""
        return tuple(range(self.ladder_step, self.ladder_max + 1, self.ladder_step))

    def alone_positions(self) -> tuple[int, ...]:
        """The ladder positions of alone_at.

        Raises:
            ValueError: If a quota of alone_at is not on the ladder.
        """
        ladder = self.ladder
        missing = [quota for quota in self.alone_at if quota not in ladder]
        if missing:
            raise ValueError(f"alone_at {missing} is not on the ladder {ladder}")
        return tuple(ladder.index(quota) for quota in self.alone_at)


def _rule(raw: Mapping[str, Any]) -> ChooseRule:
    """A ChooseRule from its YAML mapping."""
    return ChooseRule(float(raw["choose_min_relative"]), int(raw["choose_min_weeks"]))


def _check_changes(name: str, changes: Mapping[str, Any]) -> None:
    """Fail on an unknown change key or a bad option name."""
    if not NAME_PATTERN.match(name):
        raise ValueError(f"option name {name!r}: a-z, 0-9, '_' and '-' only")
    unknown = sorted(set(changes) - set(CHANGE_KEYS))
    if unknown:
        raise ValueError(f"option {name}: unknown change(s) {unknown}; expected {CHANGE_KEYS}")


def load_r6_search_settings(path: Path) -> R6SearchSettings:
    """Read configs/v2/r6_search.yaml.

    Raises:
        ValueError: On an unknown change key, a bad option name or a ladder mismatch.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base, update, chain = raw["base"], raw["update"], raw["chain"]
    for name, changes in {**base["options"], **base["ablation"]}.items():
        _check_changes(name, changes)
    settings = R6SearchSettings(
        folds=tuple(raw["folds"]),
        ladder_step=int(raw["ladder_step"]),
        ladder_max=int(raw["ladder_max"]),
        alone_at=tuple(int(quota) for quota in raw["alone_at"]),
        stage2_state=str(raw["stage2_state"]),
        profile=tuple(raw["profile"]),
        v1_profile=tuple(raw["v1_profile"]),
        alarm_seed=int(raw["alarm_seed"]),
        base_seed=int(base["seed"]),
        reference_epoch=int(base["reference_epoch"]),
        margin_seeds=tuple(int(seed) for seed in base["margin_seeds"]),
        options=dict(base["options"]),
        ablation=dict(base["ablation"]),
        combination_seeds=tuple(int(seed) for seed in base["combination"]["seeds"]),
        combination_min_options=int(base["combination"]["min_options"]),
        qualify_min_weeks=int(base["rules"]["qualify_min_weeks"]),
        base_rule=_rule(base["rules"]),
        update_folds=tuple(update["folds"]),
        update_replay=float(update["replay"]),
        update_seed=int(update["seed"]),
        update_default=(
            float(update["default"]["learning_rate"]),
            int(update["default"]["epochs"]),
        ),
        update_learning_rates=tuple(float(rate) for rate in update["learning_rates"]),
        update_epochs=tuple(int(epochs) for epochs in update["epochs"]),
        update_margin_seeds=tuple(int(seed) for seed in update["margin_seeds"]),
        update_rule=_rule(update["rules"]),
        chain_rule=_rule(chain["rules"]),
    )
    settings.alone_positions()
    return settings


# ---------------------------------------------------------------- the trainings of part B


def _sorted_changes(changes: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """The changes as sorted (key, value) pairs (lists become tuples)."""
    return tuple(
        sorted(
            (key, tuple(value) if isinstance(value, list) else value)
            for key, value in changes.items()
        )
    )


def seed_name(name: str, seed: int) -> str:
    """The name of a repeat with another seed, e.g. "baseline_seed43"."""
    return f"{name}_seed{seed}"


def first_round(settings: R6SearchSettings) -> list[TrainingOption]:
    """The trainings of part B that do not depend on a result.

    The baseline, the six options, the baseline with the margin seeds, and the ablation.
    """
    seed = settings.base_seed
    trainings = [TrainingOption(BASELINE, ROLE_BASELINE, (), seed)]
    for name, changes in settings.options.items():
        trainings.append(TrainingOption(name, ROLE_OPTION, _sorted_changes(changes), seed))
    for margin_seed in settings.margin_seeds:
        trainings.append(
            TrainingOption(seed_name(BASELINE, margin_seed), ROLE_MARGIN, (), margin_seed)
        )
    for name, changes in settings.ablation.items():
        trainings.append(TrainingOption(name, ROLE_ABLATION, _sorted_changes(changes), seed))
    return trainings


def combined_changes(
    settings: R6SearchSettings, qualifiers: Sequence[tuple[str, float]]
) -> tuple[tuple[str, Any], ...]:
    """The changes of the combination: every qualifying option's, in one training.

    Two qualifying options that change the same key (temperature 0.03 and 0.1) cannot both
    be taken; the one with the higher statistic at its best epoch is taken (committed with
    the options, docs/decisions.md 2026-12-03, "v2-s2-m1 phase 1").

    Args:
        settings: The search settings.
        qualifiers: (option name, its statistic at its best epoch) of every qualifying option.

    Raises:
        ValueError: If a name is not an option of part B.
    """
    chosen: dict[str, tuple[Any, float]] = {}
    for name, statistic in qualifiers:
        if name not in settings.options:
            raise ValueError(f"{name!r} is not an option of part B")
        for key, value in _sorted_changes(settings.options[name]):
            held = chosen.get(key)
            if held is None or statistic > held[1]:
                chosen[key] = (value, statistic)
    return tuple(sorted((key, value) for key, (value, _) in chosen.items()))


def combination_round(
    settings: R6SearchSettings, qualifiers: Sequence[tuple[str, float]]
) -> list[TrainingOption]:
    """The combination and its repeat, or nothing if fewer than min_options qualify."""
    if len(qualifiers) < settings.combination_min_options:
        return []
    changes = combined_changes(settings, qualifiers)
    first, *repeats = settings.combination_seeds
    trainings = [TrainingOption(COMBINATION, ROLE_COMBINATION, changes, first)]
    for seed in repeats:
        trainings.append(TrainingOption(seed_name(COMBINATION, seed), ROLE_REPEAT, changes, seed))
    return trainings


def option_profile(settings: R6SearchSettings, option: TrainingOption) -> tuple[str, ...]:
    """The customer fields of the option's user tower."""
    profile = option.value(PROFILE, None)
    if profile is None:
        return settings.profile
    if profile == V1_PROFILE_NAME:
        return settings.v1_profile
    raise ValueError(f"option {option.name}: profile must be {V1_PROFILE_NAME!r}, got {profile!r}")


def option_config(
    lock_config: TwoTowerConfig, option: TrainingOption, device: str
) -> TwoTowerConfig:
    """v1's locked R6 configuration with the option's changes, its seed and the device.

    Args:
        lock_config: The TwoTowerConfig of configs/locks/twotower.lock.yaml.
        option: The training.
        device: "cpu" or "cuda".
    """
    training = replace(
        lock_config.training,
        temperature=float(option.value(TEMPERATURE, lock_config.training.temperature)),
        batch_size=int(option.value(BATCH_SIZE, lock_config.training.batch_size)),
        seed=option.seed,
        device=device,
    )
    model = replace(
        lock_config.model, output_dim=int(option.value(OUTPUT_DIM, lock_config.model.output_dim))
    )
    window = replace(
        lock_config.base_window,
        window_days=int(option.value(WINDOW_DAYS, lock_config.base_window.window_days)),
    )
    return replace(
        lock_config,
        history_length=int(option.value(HISTORY_LENGTH, lock_config.history_length)),
        base_window=window,
        model=model,
        training=training,
    )


def array_key(config: TwoTowerConfig) -> str:
    """The name of a set of training arrays: its window and history, e.g. "w182_h20"."""
    return f"w{config.base_window.window_days}_h{config.history_length}"


# ---------------------------------------------------------------- the updates of part C


def learning_rate_name(learning_rate: float) -> str:
    """1e-4 -> "1e-4", 3e-4 -> "3e-4" (a label value: no ".")."""
    mantissa, exponent = f"{learning_rate:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def update_name(learning_rate: float, epochs: int) -> str:
    """The name of an update setting, e.g. "lr1e-4_e2"."""
    return f"lr{learning_rate_name(learning_rate)}_e{epochs}"


def update_options(settings: R6SearchSettings) -> list[UpdateOption]:
    """The grid of part C (the default first) and the default with the margin seeds."""
    default_rate, default_epochs = settings.update_default
    seed = settings.update_seed
    options = [
        UpdateOption(
            update_name(default_rate, default_epochs),
            ROLE_DEFAULT,
            default_rate,
            default_epochs,
            seed,
        )
    ]
    for rate in settings.update_learning_rates:
        for epochs in settings.update_epochs:
            if (rate, epochs) != settings.update_default:
                options.append(
                    UpdateOption(update_name(rate, epochs), ROLE_UPDATE_OPTION, rate, epochs, seed)
                )
    for margin_seed in settings.update_margin_seeds:
        name = seed_name(update_name(default_rate, default_epochs), margin_seed)
        options.append(
            UpdateOption(name, ROLE_UPDATE_MARGIN, default_rate, default_epochs, margin_seed)
        )
    return options


def update_config(
    base_config: TwoTowerConfig, option: UpdateOption, replay: float
) -> TwoTowerConfig:
    """The base's configuration with the weekly update of `option` (v1's chain fields)."""
    training = replace(base_config.training, fine_tune_learning_rate=option.learning_rate)
    return replace(
        base_config,
        e_update=option.epochs,
        replay=replay,
        chain_seed=option.seed,
        training=training,
    )


def find_training(trainings: Sequence[TrainingOption], name: str) -> TrainingOption:
    """The training of that name.

    Raises:
        ValueError: If there is none.
    """
    for option in trainings:
        if option.name == name:
            return option
    raise ValueError(f"{name!r} is not a training of the search")


def find_update(settings: R6SearchSettings, name: str) -> UpdateOption:
    """The update option of that name.

    Raises:
        ValueError: If there is none.
    """
    for option in update_options(settings):
        if option.name == name:
            return option
    raise ValueError(f"{name!r} is not an update option of the search")
