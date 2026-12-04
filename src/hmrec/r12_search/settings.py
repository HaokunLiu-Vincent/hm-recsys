"""The options and the rules of the search of R12 (v2-s2-m2; docs/proposal.md §5.5).

configs/v2/r12_search.yaml is committed before the first run and never extended after a
result. Every base training is the reference repository's R12 (its `reference` block)
with one architecture, one history length and one seed:

    options   sasrec_id, sasrec_mm, gru4rec_mm x history 20, 50; seed 42 (six trainings)
    default   sasrec_id with history 20 (the reference's first), at epoch 5 (its planned
              last epoch)
    margin    the default with seeds 43 and 44

A weekly-update option of part C is a learning rate and a number of epochs with the
reference's replay, from the base of part B; the margin repeats the default update with
update seeds 43 and 44. The update options and their names are those of the search of R6
(hmrec.r6_search.settings: UpdateOption, update_name, seed_name).

Option names are label values of the jobs (a-z, 0-9, "_", "-"), e.g. "sasrec_mm_h50".

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.r6_search.settings import (
    NAME_PATTERN,
    ROLE_DEFAULT,
    ROLE_MARGIN,
    ROLE_OPTION,
    ROLE_UPDATE_MARGIN,
    ROLE_UPDATE_OPTION,
    ChooseRule,
    UpdateOption,
    seed_name,
    update_name,
)
from hmrec.recall_v2.sequential.settings import (
    ARCHITECTURES,
    R12Config,
    parse_r12_config,
    with_base,
    with_update,
)

R6_V2 = "r6_v2"  # the reference rows: v2's R6 file of the stage-2 state, measured as R12 is


@dataclass(frozen=True)
class BaseTraining:
    """One base training of part B.

    Attributes:
        name: e.g. "sasrec_mm_h50", or "sasrec_id_h20_seed43" for a margin seed.
        role: default, option or margin.
        architecture: One of ARCHITECTURES.
        history_length: L.
        seed: The training seed (initial weights, dropout, the order of the examples).
    """

    name: str
    role: str
    architecture: str
    history_length: int
    seed: int


@dataclass(frozen=True)
class R12SearchSettings:
    """configs/v2/r12_search.yaml (see the file for every field's meaning)."""

    folds: tuple[str, ...]
    ladder_step: int
    ladder_max: int
    alone_at: tuple[int, ...]
    r6_quota: int
    r6_file: str
    stage2_state: str
    reference: R12Config
    base_seed: int
    architectures: tuple[str, ...]
    history_lengths: tuple[int, ...]
    default: tuple[str, int]
    reference_epoch: int
    margin_seeds: tuple[int, ...]
    base_rule: ChooseRule
    update_folds: tuple[str, ...]
    update_replay: float
    update_seed: int
    update_default: tuple[float, int]
    update_learning_rates: tuple[float, ...]
    update_epochs: tuple[int, ...]
    update_margin_seeds: tuple[int, ...]
    update_rule: ChooseRule

    @property
    def ladder(self) -> tuple[int, ...]:
        """The quota ladder: ladder_step, 2 x ladder_step, ..., ladder_max."""
        return tuple(range(self.ladder_step, self.ladder_max + 1, self.ladder_step))

    @property
    def epochs(self) -> int:
        """Epochs of every base training (the reference's planned 5)."""
        return self.reference.training.epochs

    def alone_positions(self) -> tuple[int, ...]:
        """The ladder positions of alone_at.

        Raises:
            ValueError: If a quota of alone_at is not on the ladder.
        """
        missing = [quota for quota in self.alone_at if quota not in self.ladder]
        if missing:
            raise ValueError(f"alone_at {missing} is not on the ladder {self.ladder}")
        return tuple(self.ladder.index(quota) for quota in self.alone_at)


def _rule(raw: Mapping[str, Any]) -> ChooseRule:
    """A ChooseRule from its YAML mapping."""
    return ChooseRule(float(raw["choose_min_relative"]), int(raw["choose_min_weeks"]))


def check_settings(settings: R12SearchSettings) -> None:
    """Fail on settings that contradict each other.

    Raises:
        ValueError: If the default is not one of the options, the reference epoch is not a
            trained epoch, the update weeks do not follow the first week, the update's
            replay is not the reference's, or R6's quota is below the ladder's maximum.
    """
    settings.alone_positions()
    architecture, history = settings.default
    if architecture not in settings.architectures or history not in settings.history_lengths:
        raise ValueError(f"the default {settings.default} is not one of the options")
    unknown = sorted(set(settings.architectures) - set(ARCHITECTURES))
    if unknown:
        raise ValueError(f"unknown architectures {unknown}")
    if not 1 <= settings.reference_epoch <= settings.epochs:
        raise ValueError(f"reference_epoch {settings.reference_epoch} is not a trained epoch")
    if settings.update_folds != settings.folds[1:]:
        raise ValueError(
            f"the update weeks {settings.update_folds} must follow {settings.folds[0]}"
        )
    if settings.update_replay != settings.reference.chain.replay:
        raise ValueError("the update's replay is the reference's")
    if settings.r6_quota < settings.ladder_max:
        raise ValueError("the shared-hit share compares R12 at its maximum with a deeper R6")


def load_r12_search_settings(path: Path) -> R12SearchSettings:
    """Read configs/v2/r12_search.yaml.

    Raises:
        ValueError: On a bad reference block or settings that contradict each other.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base, update = raw["base"], raw["update"]
    settings = R12SearchSettings(
        folds=tuple(raw["folds"]),
        ladder_step=int(raw["ladder_step"]),
        ladder_max=int(raw["ladder_max"]),
        alone_at=tuple(int(quota) for quota in raw["alone_at"]),
        r6_quota=int(raw["r6_quota"]),
        r6_file=str(raw["r6_file"]),
        stage2_state=str(raw["stage2_state"]),
        reference=parse_r12_config(raw["reference"], "reference"),
        base_seed=int(base["seed"]),
        architectures=tuple(base["architectures"]),
        history_lengths=tuple(int(length) for length in base["history_lengths"]),
        default=(str(base["default"]["architecture"]), int(base["default"]["history_length"])),
        reference_epoch=int(base["reference_epoch"]),
        margin_seeds=tuple(int(seed) for seed in base["margin_seeds"]),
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
    )
    check_settings(settings)
    return settings


# ---------------------------------------------------------------- the trainings of part B


def training_name(architecture: str, history_length: int) -> str:
    """The name of an option, e.g. "gru4rec_mm_h50".

    Raises:
        ValueError: If the name is not a label value.
    """
    name = f"{architecture}_h{history_length}"
    if not NAME_PATTERN.match(name):
        raise ValueError(f"option name {name!r}: a-z, 0-9, '_' and '-' only")
    return name


def default_name(settings: R12SearchSettings) -> str:
    """The default's name ("sasrec_id_h20")."""
    return training_name(*settings.default)


def base_trainings(settings: R12SearchSettings) -> list[BaseTraining]:
    """The trainings of part B: the default, the other options, the margin seeds."""
    architecture, history = settings.default
    seed = settings.base_seed
    trainings = [BaseTraining(default_name(settings), ROLE_DEFAULT, architecture, history, seed)]
    for option_architecture in settings.architectures:
        for option_history in settings.history_lengths:
            if (option_architecture, option_history) == settings.default:
                continue
            name = training_name(option_architecture, option_history)
            trainings.append(
                BaseTraining(name, ROLE_OPTION, option_architecture, option_history, seed)
            )
    for margin_seed in settings.margin_seeds:
        name = seed_name(default_name(settings), margin_seed)
        trainings.append(BaseTraining(name, ROLE_MARGIN, architecture, history, margin_seed))
    return trainings


def find_training(settings: R12SearchSettings, name: str) -> BaseTraining:
    """The training of that name.

    Raises:
        ValueError: If there is none.
    """
    for training in base_trainings(settings):
        if training.name == name:
            return training
    raise ValueError(f"{name!r} is not a training of the search of R12")


def training_config(settings: R12SearchSettings, training: BaseTraining) -> R12Config:
    """The reference's R12 with the training's architecture, history and seed."""
    return with_base(
        settings.reference, training.architecture, training.history_length, training.seed
    )


# ---------------------------------------------------------------- the updates of part C


def update_options(settings: R12SearchSettings) -> list[UpdateOption]:
    """The grid of part C (the default first) and the default with the margin seeds."""
    default_rate, default_epochs = settings.update_default
    seed = settings.update_seed
    default = update_name(default_rate, default_epochs)
    options = [UpdateOption(default, ROLE_DEFAULT, default_rate, default_epochs, seed)]
    for rate in settings.update_learning_rates:
        for epochs in settings.update_epochs:
            if (rate, epochs) != settings.update_default:
                options.append(
                    UpdateOption(update_name(rate, epochs), ROLE_UPDATE_OPTION, rate, epochs, seed)
                )
    for margin_seed in settings.update_margin_seeds:
        options.append(
            UpdateOption(
                seed_name(default, margin_seed),
                ROLE_UPDATE_MARGIN,
                default_rate,
                default_epochs,
                margin_seed,
            )
        )
    return options


def find_update(settings: R12SearchSettings, name: str) -> UpdateOption:
    """The update option of that name.

    Raises:
        ValueError: If there is none.
    """
    for option in update_options(settings):
        if option.name == name:
            return option
    raise ValueError(f"{name!r} is not an update option of the search of R12")


def update_config(base_config: R12Config, option: UpdateOption) -> R12Config:
    """The base's configuration with the update's learning rate, epochs and seed."""
    return with_update(base_config, option.learning_rate, option.epochs, option.seed)
