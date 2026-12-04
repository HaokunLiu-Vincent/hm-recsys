"""The settings of the union search (v2-s2-m3; docs/proposal.md §5.6).

configs/v2/union_search.yaml is committed before the first run and never extended after a
result. A channel's file is either a frozen file of v2-s1-m1 (recall/{fold}/<channel>.parquet,
`step`) or a file of the recall searches (search/{fold}/<name>.parquet, `search`) in the
stage-2 state. Quotas are in candidates per query; a channel's ladder is 0, step, 2 x step, ...
up to its maximum, and a `whole` channel is in the union at its maximum from the start.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

STEP_SOURCE = "step"  # a frozen file of v2-s1-m1
SEARCH_SOURCE = "search"  # a file of the recall searches
SLICES = ("new_article", "no_history")

type Quotas = dict[str, int]


@dataclass(frozen=True)
class ChannelFile:
    """Where one channel's candidates are, and how deep.

    Attributes:
        channel: The channel, e.g. "r6_twotower".
        source: STEP_SOURCE or SEARCH_SOURCE.
        name: The step or the search output's name.
        max_cutoff: The deepest quota (its file holds at least this many rows per query
            where the channel has them). 0 for a reference file (its quota is the cutoff).
        whole: In the union at its maximum from the start (R2, R3).
    """

    channel: str
    source: str
    name: str
    max_cutoff: int
    whole: bool


@dataclass(frozen=True)
class UnionSettings:
    """configs/v2/union_search.yaml (see the file for every field's meaning)."""

    folds: tuple[str, ...]
    stage2_state: str
    channels: tuple[ChannelFile, ...]
    r6_vectors: str
    r6_shallow_file: str
    r6_shallow_max: int
    reference_name: str
    reference_files: tuple[ChannelFile, ...]
    reference_quotas: Quotas
    step: int
    budgets: tuple[int, ...]
    rrf_k: int
    rrf_top: int
    new_article_days: int
    recent_purchase_days: int
    min_relative: float
    min_weeks: int
    inclusion_candidates: tuple[str, ...]
    slice_channels: Mapping[str, str]
    add_one_in_base: tuple[str, ...]
    query_chunk_size: int
    local_folder: str

    @property
    def channel_names(self) -> tuple[str, ...]:
        """The union's channels, in the order R1 ... R12."""
        return tuple(item.channel for item in self.channels)

    def max_cutoffs(self) -> Quotas:
        """Channel -> its maximum cutoff."""
        return {item.channel: item.max_cutoff for item in self.channels}

    def start_quotas(self, channels: tuple[str, ...]) -> Quotas:
        """The allocation's start for a set of channels: the whole ones at their maximum."""
        return {
            item.channel: (item.max_cutoff if item.whole else 0)
            for item in self.channels
            if item.channel in channels
        }


def channel_file(channel: str, raw: Mapping[str, Any], reference: bool) -> ChannelFile:
    """One ChannelFile from its YAML mapping.

    Raises:
        ValueError: Unless exactly one of `step` and `search` names the file.
    """
    sources = [key for key in (STEP_SOURCE, SEARCH_SOURCE) if key in raw]
    if len(sources) != 1:
        raise ValueError(f"{channel}: name its file with exactly one of step or search")
    source = sources[0]
    max_cutoff = 0 if reference else int(raw["max"])
    return ChannelFile(channel, source, str(raw[source]), max_cutoff, bool(raw.get("whole", False)))


def check_settings(settings: UnionSettings) -> None:
    """Fail on settings that contradict each other.

    Raises:
        ValueError: If a maximum is not a multiple of the step (a whole channel excepted),
            an inclusion or base channel is not a channel, a slice is unknown, or the
            reference's quotas do not name its files.
    """
    names = set(settings.channel_names)
    for item in settings.channels:
        if not item.whole and (item.max_cutoff <= 0 or item.max_cutoff % settings.step):
            raise ValueError(f"{item.channel}: its maximum must be a multiple of {settings.step}")
    unknown = (set(settings.inclusion_candidates) | set(settings.add_one_in_base)) - names
    if unknown or set(settings.slice_channels) - set(settings.inclusion_candidates):
        raise ValueError(f"inclusion or base names unknown channels: {sorted(unknown)}")
    if set(settings.slice_channels.values()) - set(SLICES):
        raise ValueError(f"a slice must be one of {SLICES}")
    if set(settings.reference_quotas) != {item.channel for item in settings.reference_files}:
        raise ValueError("the reference's quotas must name exactly its files")
    if sorted(settings.budgets) != list(settings.budgets):
        raise ValueError("the budgets must be ascending")


def load_union_settings(path: Path) -> UnionSettings:
    """Read configs/v2/union_search.yaml.

    Raises:
        ValueError: On settings that contradict each other.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    reference, inclusion = raw["reference"], raw["inclusion"]
    settings = UnionSettings(
        folds=tuple(raw["folds"]),
        stage2_state=str(raw["stage2_state"]),
        channels=tuple(channel_file(name, item, False) for name, item in raw["channels"].items()),
        r6_vectors=str(raw["r6_deep"]["vectors"]),
        r6_shallow_file=str(raw["r6_deep"]["shallow_file"]),
        r6_shallow_max=int(raw["r6_deep"]["shallow_max"]),
        reference_name=str(reference["name"]),
        reference_files=tuple(
            channel_file(name, item, True) for name, item in reference["files"].items()
        ),
        reference_quotas={name: int(quota) for name, quota in reference["quotas"].items()},
        step=int(raw["step"]),
        budgets=tuple(int(budget) for budget in raw["budgets"]),
        rrf_k=int(raw["rrf"]["k"]),
        rrf_top=int(raw["rrf"]["top"]),
        new_article_days=int(raw["slices"]["new_article_days"]),
        recent_purchase_days=int(raw["slices"]["recent_purchase_days"]),
        min_relative=float(inclusion["min_relative"]),
        min_weeks=int(inclusion["min_weeks"]),
        inclusion_candidates=tuple(inclusion["candidates"]),
        slice_channels=dict(inclusion["slice_channels"]),
        add_one_in_base=tuple(raw["add_one_in_base"]),
        query_chunk_size=int(raw["query_chunk_size"]),
        local_folder=str(raw["local_folder"]),
    )
    check_settings(settings)
    return settings
