"""The base fit and one weekly update of R12 (v2-s2-m2; docs/proposal.md §5.5).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/sequential/chain.py: _weekly_rows and _fit_window). An update trained
through week w first predicts week w + 1; the base predicts D1 (and, in the search, every
D week alone).

    base     targets of [D1 - base_window_days, D1), all of them, the base's epochs and
             learning rate, shuffle_day 0
    update   targets of [w_end - week_days - replay_window_days, w_end), where w_end is
             the first day after week w: every target of the week w (new rows) and as
             many replay rows as replay asks for, drawn without replacement from the
             replay window, with a NEW Adam, e_update epochs, the update's learning rate
             and the update seed; shuffle_day is the week's first day index

The rows of an update are the purchases of week w: the caller records that read first.
The reference's publication of checkpoints (a lock on the folder, sidecar files, the
checkpoint registry) is replaced by the search's records (hmrec.r12_search).

Reproducibility. An update runs with torch's usual algorithms, and on a GPU two updates of one week
from one model give different weights (v2-s6-m2 found 0 of 18 tensors equal). Its caller may ask
for torch's deterministic algorithms, the setting R6's fine-tune has on Linux since stage 3
(update_runtime; v2-s6-m3, part C2). It changes how torch computes, never what: no hyperparameter,
seed or row. The setting is off unless the caller turns it on (configs/v2/tick.yaml, r12_update).

Torch side; no lightgbm.
"""

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import polars as pl

from hmrec.config import MemoryConfig
from hmrec.data.day_index import date_to_day_index
from hmrec.data.folds import Fold
from hmrec.recall.twotower.chain import REPLAY_STREAM, replay_count
from hmrec.recall.twotower.data import DeviceItemFeatures
from hmrec.recall.twotower.fine_tune_runtime import SETTING_NONE, r6_fine_tune_runtime
from hmrec.recall_v2.sequential.data import SequenceSamples, build_sequence_samples
from hmrec.recall_v2.sequential.model import SequentialModel
from hmrec.recall_v2.sequential.settings import R12Config
from hmrec.recall_v2.sequential.train import EpochResult, fit_sequences


@dataclass(frozen=True)
class WeekRows:
    """The rows of one weekly update.

    Attributes:
        rows: int64 [n_new + n_replay]: the week's rows, then the replay rows (sorted).
        n_new: Targets of the trained week.
        n_replay: Replay rows drawn from the weeks before it.
    """

    rows: np.ndarray
    n_new: int
    n_replay: int


@contextmanager
def update_runtime(deterministic: bool, platform: str = sys.platform) -> Iterator[str]:
    """The runtime of an update: R6's fine-tune's when `deterministic`, else nothing changed.

    Args:
        deterministic: True for torch's deterministic algorithms. They are used on Linux only, as
            R6's fine-tune uses them; on macOS nothing is ever switched on (AGENTS.md §12).
        platform: sys.platform of this process.

    Yields:
        The name of the setting in force inside the block: "deterministic" or "none".
    """
    if not deterministic:
        yield SETTING_NONE
        return
    with r6_fine_tune_runtime(platform) as setting:
        yield setting


def update_rows(samples: SequenceSamples, week_day: int, replay: float, seed: int) -> WeekRows:
    """Every target of the week (t_dat_day >= week_day) and the replay draw before it.

    The replay rows are drawn without replacement with numpy's generator seeded by
    (seed, week_day, REPLAY_STREAM), as v1's R6 chain draws its replay.

    Raises:
        ValueError: If the week has no target, or the replay window is too small.
    """
    new = np.flatnonzero(samples.t_dat_day >= week_day)
    if new.size == 0:
        raise ValueError("an R12 update has no target in its week")
    pool = np.flatnonzero(samples.t_dat_day < week_day)
    n_replay = replay_count(int(new.size), replay)
    if n_replay > pool.size:
        raise ValueError(f"an R12 update needs {n_replay} replay rows; its window has {pool.size}")
    rng = np.random.default_rng([seed, week_day, REPLAY_STREAM])
    drawn = np.sort(rng.choice(pool, size=n_replay, replace=False))
    return WeekRows(np.concatenate((new, drawn)), int(new.size), n_replay)


def base_samples(
    transactions: pl.LazyFrame, config: R12Config, first_week: Fold, day_zero: date, n_articles: int
) -> SequenceSamples:
    """The base's examples: the targets of [D1 - base_window_days, D1) with a history."""
    return build_sequence_samples(
        transactions,
        first_week.anchor,
        day_zero,
        config.base_window_days,
        config.history_length,
        n_articles,
    )


def fit_base(
    model: SequentialModel,
    features: DeviceItemFeatures,
    samples: SequenceSamples,
    config: R12Config,
    memory: MemoryConfig,
    on_epoch: Callable[[EpochResult], None] | None = None,
) -> list[EpochResult]:
    """The base: every example, config.training.epochs epochs at the base learning rate."""
    training = config.training
    schedule = (training, training.epochs, training.learning_rate, 0)
    rows = np.arange(samples.n_samples)
    return fit_sequences(model, features, samples, rows, schedule, memory, on_epoch)


def fit_update(
    model: SequentialModel,
    features: DeviceItemFeatures,
    transactions: pl.LazyFrame,
    config: R12Config,
    week: Fold,
    day_zero: date,
    memory: MemoryConfig,
) -> tuple[list[EpochResult], WeekRows]:
    """One weekly update on the week `week` (its purchases and the replay before it).

    Args:
        model: The model the update starts from (changed in place).
        features: The item feature table on the model's device.
        transactions: Processed transactions (lazy); only t_dat before the day after the
            week is read (hmrec.data.asof).
        config: The base's configuration with the update's setting (with_update).
        week: The trained week (a D week whose purchases the caller recorded reading).
        day_zero: Day 0 of t_dat_day.
        memory: The memory line.

    Raises:
        ValueError: If the week is not config.chain.week_days long.
    """
    chain = config.chain
    if week.label_days != chain.week_days:
        raise ValueError(f"{week.name} has {week.label_days} days; an update trains on 7")
    samples = build_sequence_samples(
        transactions,
        week.label_end_exclusive,
        day_zero,
        chain.week_days + chain.replay_window_days,
        config.history_length,
        int(features.codes.shape[0]) - 1,
    )
    week_day = date_to_day_index(week.anchor, day_zero)
    rows = update_rows(samples, week_day, chain.replay, chain.seed)
    # The update seed orders the rows and seeds dropout (the base's seed is not used).
    training = replace(config.training, seed=chain.seed)
    schedule = (training, chain.e_update, config.training.fine_tune_learning_rate, week_day)
    results = fit_sequences(model, features, samples, rows.rows, schedule, memory)
    return results, rows
