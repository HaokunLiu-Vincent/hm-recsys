"""The settings of part A's second run, at a uniform ceiling (v2-s2-m3; docs/proposal.md §5.6).

configs/v2/union_ceiling.yaml is committed before the first run and never extended after a
result. The first run's settings (configs/v2/union_search.yaml) are read as they are for what
this run keeps unchanged: the reference, the RRF order, the slices, the inclusion rule, the
start of add one in and the step. allocation_settings derives from both the UnionSettings the
allocation code reads: every channel up to the ceiling, R2 and R3 whole at their cap.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from hmrec.union_search.settings import (
    SEARCH_SOURCE,
    STEP_SOURCE,
    ChannelFile,
    UnionSettings,
    check_settings,
)

V1_LOCK, SELECTED, VECTORS = "v1_lock", "selected", "vectors"
GENERATION_TABLE = "ceiling_generation"  # {state}/results/ceiling_generation_{fold}.csv
MEASURE_STEP = "measure"  # a week job's last step: Table 1's sums and the material
HOWS = (V1_LOCK, SELECTED, VECTORS)


@dataclass(frozen=True)
class CeilingChannel:
    """How one channel is generated at the ceiling, and the old file it is compared with.

    Attributes:
        channel: e.g. "r6_twotower".
        how: V1_LOCK (R1-R5), SELECTED (R7-R11) or VECTORS (R6, R12).
        vectors: The folder of the week's vectors in the stage-2 state (VECTORS; R7's R6
            vectors), "" if none.
        compare: The old file in the stage-2 state (source STEP_SOURCE or SEARCH_SOURCE).
        compare_max: Its depth: the new file's rows with rank <= this are compared with it.
    """

    channel: str
    how: str
    vectors: str
    compare: ChannelFile
    compare_max: int


@dataclass(frozen=True)
class CeilingSettings:
    """configs/v2/union_ceiling.yaml (see the file for every field's meaning)."""

    folds: tuple[str, ...]
    stage2_state: str
    state: str
    ceiling: int
    query_chunk_size: int
    k_grid: tuple[int, ...]
    map_k: int
    channels: tuple[CeilingChannel, ...]
    whole: Mapping[str, int]
    stop_above: int
    budgets: tuple[int, ...]
    decided_budgets: tuple[int, ...]
    single_budgets: tuple[int, ...]
    alone: tuple[str, ...]
    without: str
    check_values: Mapping[str, tuple[int, float]]
    whole_gain_flag: float
    check_exempt: tuple[str, ...]
    refit_channel: str
    refit_depths: tuple[int, ...]
    refit_max_relative: float
    local_folder: str

    @property
    def channel_names(self) -> tuple[str, ...]:
        """The channels, in the order R1 ... R12."""
        return tuple(item.channel for item in self.channels)

    def channel(self, name: str) -> CeilingChannel:
        """One channel's settings.

        Raises:
            KeyError: For an unknown channel.
        """
        for item in self.channels:
            if item.channel == name:
                return item
        raise KeyError(name)

    def depth(self, channel: str) -> int:
        """The deepest rank the union reads of a channel: its whole cap, else the ceiling."""
        return int(self.whole.get(channel, self.ceiling))


def ceiling_channel(name: str, raw: Mapping[str, Any]) -> CeilingChannel:
    """One CeilingChannel from its YAML mapping.

    Raises:
        ValueError: For an unknown `how`, or a compare file not named by exactly one source.
    """
    how = str(raw["how"])
    if how not in HOWS:
        raise ValueError(f"{name}: how must be one of {HOWS}, got {how!r}")
    compare = raw["compare"]
    sources = [key for key in (STEP_SOURCE, SEARCH_SOURCE) if key in compare]
    if len(sources) != 1:
        raise ValueError(f"{name}: name its old file with exactly one of step or search")
    vectors = str(raw.get("vectors", raw.get("r6_vectors", "")))
    if how == VECTORS and not vectors:
        raise ValueError(f"{name}: a vector channel names its vectors folder")
    old = ChannelFile(name, sources[0], str(compare[sources[0]]), int(compare["max"]), False)
    return CeilingChannel(name, how, vectors, old, int(compare["max"]))


def check_ceiling_settings(settings: CeilingSettings) -> None:
    """Fail on settings that contradict each other.

    Raises:
        ValueError: If the K grid is not ascending within the ceiling, a whole cap is above
            the ceiling, a budget list is not ascending, a named channel is unknown, or a
            depth to compare is above the ceiling.
    """
    names = set(settings.channel_names)
    grid = list(settings.k_grid)
    if grid != sorted(set(grid)) or grid[0] < 1 or grid[-1] != settings.ceiling:
        raise ValueError("the K grid must be ascending, from 1 up to the ceiling")
    if any(cap > settings.ceiling or cap not in grid for cap in settings.whole.values()):
        raise ValueError("a whole channel's cap must be a K of the grid")
    if any(k not in grid for k, _ in settings.check_values.values()):
        raise ValueError("every check value's K must be a K of the grid")
    refit = settings.channel(settings.refit_channel) if settings.refit_channel in names else None
    if refit is not None and any(
        depth not in grid or depth > refit.compare_max for depth in settings.refit_depths
    ):
        raise ValueError("every refit depth is a K of the grid within the old file's depth")
    for budgets in (settings.budgets, settings.decided_budgets, settings.single_budgets):
        if list(budgets) != sorted(budgets):
            raise ValueError("budgets must be ascending")
    named = {
        *settings.whole, *settings.alone, settings.without, *settings.check_values,
        *settings.check_exempt, settings.refit_channel,
    }  # fmt: skip
    if named - names:
        raise ValueError(f"unknown channels: {sorted(named - names)}")
    if any(item.compare_max > settings.ceiling for item in settings.channels):
        raise ValueError("an old file's depth is above the ceiling")
    if set(settings.decided_budgets) - set(settings.budgets):
        raise ValueError("every decided budget is a budget of the curve")


def load_ceiling_settings(path: Path) -> CeilingSettings:
    """Read configs/v2/union_ceiling.yaml.

    Raises:
        ValueError: On settings that contradict each other.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    allocation, single = raw["allocation"], raw["single_vs_union"]
    settings = CeilingSettings(
        folds=tuple(raw["folds"]),
        stage2_state=str(raw["stage2_state"]),
        state=str(raw["state"]),
        ceiling=int(raw["ceiling"]),
        query_chunk_size=int(raw["query_chunk_size"]),
        k_grid=tuple(int(k) for k in raw["k_grid"]),
        map_k=int(raw["map_k"]),
        channels=tuple(ceiling_channel(name, item) for name, item in raw["channels"].items()),
        whole={name: int(cap) for name, cap in allocation["whole"].items()},
        stop_above=int(allocation["stop_above"]),
        budgets=tuple(int(budget) for budget in allocation["budgets"]),
        decided_budgets=tuple(int(budget) for budget in allocation["decided_budgets"]),
        single_budgets=tuple(int(budget) for budget in single["budgets"]),
        alone=tuple(single["alone"]),
        without=str(single["without"]),
        check_values={
            name: (int(item["k"]), float(item["recall"]))
            for name, item in raw["check_values"].items()
        },
        whole_gain_flag=float(raw["whole_gain_flag"]),
        check_exempt=tuple(raw["check_exempt"]),
        refit_channel=str(raw["refit_check"]["channel"]),
        refit_depths=tuple(int(depth) for depth in raw["refit_check"]["depths"]),
        refit_max_relative=float(raw["refit_check"]["max_relative"]),
        local_folder=str(raw["local_folder"]),
    )
    check_ceiling_settings(settings)
    return settings


def allocation_settings(union: UnionSettings, ceiling: CeilingSettings) -> UnionSettings:
    """The first run's settings with every channel up to the ceiling (R2, R3 whole at cap).

    Only the channels' depths and the budgets change: the step, the inclusion rule, the
    slices, the RRF order, the reference and the start of add one in are the first run's.
    A channel's `name` here is its folder of this run (the channel itself).

    Raises:
        ValueError: If the two files do not name the same channels in the same order.
    """
    if union.channel_names != ceiling.channel_names:
        raise ValueError("the two settings files name other channels or another order")
    channels = tuple(
        ChannelFile(name, SEARCH_SOURCE, name, ceiling.depth(name), name in ceiling.whole)
        for name in ceiling.channel_names
    )
    derived = replace(
        union,
        folds=ceiling.folds,
        channels=channels,
        budgets=ceiling.budgets,
        query_chunk_size=ceiling.query_chunk_size,
        local_folder=ceiling.local_folder,
    )
    check_settings(derived)
    return derived


def week_steps(settings: CeilingSettings) -> list[str]:
    """A week job's steps: every channel at the ceiling, then the measure step."""
    return [*settings.channel_names, MEASURE_STEP]
