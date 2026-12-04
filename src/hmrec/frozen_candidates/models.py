"""The models of R6's and R12's chains in part C (v2-s2-m3; docs/proposal.md §5.6; torch side).

The chain jobs (hmrec.frozen_candidates.chains) and the week jobs
(hmrec.frozen_candidates.week) build and load the chain models through this module, so both
use one configuration per chain:

    R6    v1's locked R6 configuration (configs/locks/twotower.lock.yaml) with the base
          option of the search of R6 (configs/v2/r6_search.yaml) and the lock's update
    R12   the reference configuration of the search of R12 (configs/v2/r12_search.yaml) with
          the base training and the lock's update

The lock names the update by name and with its learning rate, epochs and seed; the search's
option of that name must hold the same values (check_update). Every model file is loaded only
after its sha256 is checked.

Torch side; no lightgbm.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from hmrec.config import TwoTowerConfig, parse_twotower_config
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.lock import ChainModel
from hmrec.locks import check_file_sha256
from hmrec.r6_search.models import (
    ModelTables,
    load_checked_model,
    load_model_tables,
)
from hmrec.r6_search.settings import (
    R6SearchSettings,
    UpdateOption,
    find_training,
    find_update,
    first_round,
    load_r6_search_settings,
    option_config,
    option_profile,
    update_config,
)
from hmrec.r12_search.settings import find_training as find_r12_training
from hmrec.r12_search.settings import find_update as find_r12_update
from hmrec.r12_search.settings import load_r12_search_settings, training_config
from hmrec.r12_search.settings import update_config as r12_update_config
from hmrec.recall.locked import load_locked_recall
from hmrec.recall.twotower.infer import TwoTowerResources
from hmrec.recall.twotower.train import load_checkpoint
from hmrec.recall_v2.sequential.model import SequentialModel
from hmrec.recall_v2.sequential.settings import R12Config
from hmrec.recall_v2.sequential.train import (
    ItemTables,
    load_item_tables,
    load_sequence_checkpoint,
    new_model,
    tables_identity,
)


def base_name(chain: ChainModel) -> str:
    """The base's training name, e.g. "history_50" of "history_50@2"."""
    return chain.base.split("@")[0]


def check_update(chain: ChainModel, option: UpdateOption) -> None:
    """The lock's update must be the search's option of that name.

    Raises:
        ValueError: If the learning rate, the epochs or the seed differ.
    """
    found = {
        "name": option.name,
        "learning_rate": option.learning_rate,
        "epochs": option.epochs,
        "seed": option.seed,
    }
    if dict(chain.update) != found:
        raise ValueError(f"{chain.chain}: the lock's update {dict(chain.update)} is not {found}")


@dataclass(frozen=True)
class R6Setup:
    """v2's R6 as the chain and the week jobs use it.

    Attributes:
        config: The update's configuration on the job's device.
        settings: configs/v2/r6_search.yaml (the alarm seed, the replay).
        tables: The tables of the base's profile (the age bucket only).
    """

    config: TwoTowerConfig
    settings: R6SearchSettings
    tables: ModelTables


def r6_setup(run: FrozenRun, chain: ChainModel) -> R6Setup:
    """The configuration and tables of v2's R6 for the lock's chain."""
    settings = load_r6_search_settings(run.paths.r6_search_config_file)
    base = find_training(first_round(settings), base_name(chain))
    option = find_update(settings, str(chain.update["name"]))
    check_update(chain, option)
    lock_config = parse_twotower_config(load_locked_recall(run.paths).twotower.channel.config)
    base_config = option_config(lock_config, base, run.device)
    config = update_config(base_config, option, settings.update_replay)
    tables = load_model_tables(run.paths, run.preprocess, option_profile(settings, base))
    return R6Setup(config, settings, tables)


def load_r6_model(run: FrozenRun, setup: R6Setup, file: Path, sha256: str) -> TwoTowerResources:
    """An R6 model file on the job's device, in eval mode, after its sha256 is checked."""
    return load_checked_model(
        setup.tables, setup.config, run.preprocess, file, sha256, torch.device(run.device)
    )


def load_r6_start(run: FrozenRun, setup: R6Setup, chain: ChainModel) -> TwoTowerResources:
    """The lock's model that predicts D4, on the job's device, in eval mode.

    The update checkpoints of v2-s2-m1 hold no model identity (the search's update wrote
    none; its base checkpoints do). So the base's checkpoint is loaded first, with its sha256
    and its identity checked against the tables of this job, and then the start's weights,
    after the start's sha256 is checked; their shapes must match the model exactly.
    """
    base = run.stage2.state_root / chain.base_file
    resources = load_r6_model(run, setup, base, chain.base_sha256)
    start = run.stage2.state_root / chain.start_file
    check_file_sha256(start, chain.start_sha256)
    load_checkpoint(resources.model, start)
    resources.model.eval()
    return resources


def r12_config(run: FrozenRun, chain: ChainModel) -> R12Config:
    """The base training's R12Config with the lock's update."""
    settings = load_r12_search_settings(run.paths.r12_search_config_file)
    base = find_r12_training(settings, base_name(chain))
    option = find_r12_update(settings, str(chain.update["name"]))
    check_update(chain, option)
    return r12_update_config(training_config(settings, base), option)


def load_r12_model(
    run: FrozenRun, config: R12Config, tables: ItemTables, file: Path, sha256: str
) -> SequentialModel:
    """An R12 model file on the job's device, in eval mode, after its sha256 and identity."""
    model = new_model(config, tables, run.preprocess)
    load_sequence_checkpoint(model, file, sha256, tables_identity(config, tables))
    return model.to(torch.device(run.device)).eval()


def r12_tables(run: FrozenRun) -> ItemTables:
    """The article tables R12 reads."""
    return load_item_tables(run.paths, run.preprocess)
