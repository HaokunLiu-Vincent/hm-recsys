"""The settings of the recall search and its configurations (v2-s2-m0; docs/proposal.md §5.3).

configs/v2/recall_search.yaml, committed before the first run. A configuration is one option
per axis of a channel's grid (every combination), or an ablation (the default with some
fields set). Its name is "{channel}.{option}.{option}" or "{channel}.{ablation}", and its
file in the state is search/{fold}/{name}.parquet.

This module imports neither polars, torch nor lightgbm.
"""

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from hmrec.config import check_keys, get_int, get_mapping, get_str, get_str_list, load_yaml
from hmrec.locks import ALL_CHANNELS, R6_CHANNEL
from hmrec.recall_v2.settings import (
    NEW_CHANNELS,
    ChannelConfig,
    R8Config,
    parse_channel_config,
)

R1 = "r1_popularity"
R6_POOLS = ("active", "sold28")
SEARCHED = (*NEW_CHANNELS, R6_CHANNEL)
DEFAULT_ROLE = "default"
GRID_ROLE = "grid"
ABLATION_ROLE = "ablation"
SLICES = ("new_article", "no_history")


@dataclass(frozen=True)
class Configuration:
    """One configuration of the search.

    Attributes:
        name: "{channel}.{option}.{option}" (grid) or "{channel}.{ablation}".
        channel: The channel.
        role: "default", "grid" or "ablation".
        options: (axis, option) pairs of a grid point; () for an ablation.
        config: The channel's config with the quota at its maximum cutoff; for R6, the pool
            ("active" or "sold28").
    """

    name: str
    channel: str
    role: str
    options: tuple[tuple[str, str], ...]
    config: ChannelConfig | str


@dataclass(frozen=True)
class SearchSettings:
    """configs/v2/recall_search.yaml.

    Attributes:
        folds: The D weeks.
        reference_quotas: The six v1 channels' quotas in the base union.
        quota_step: The step of every quota ladder (50).
        max_cutoffs: The maximum cutoff of R1, R6 and R7-R11.
        defaults: Channel -> the fields of its default config (no quota).
        grids: Channel -> axis -> option -> the fields it sets (first option: the default's).
        ablations: Channel -> ablation -> the fields it sets on the default.
        new_article_days: The window of the new-article slice.
        channel_slices: Channel -> the slice it is compared on next to the rule.
        r10_comparison: The v1 channel reported next to R10 at the same quotas.
        query_chunk_size: Queries per chunk of the evaluation.
    """

    folds: tuple[str, ...]
    reference_quotas: Mapping[str, int]
    quota_step: int
    max_cutoffs: Mapping[str, int]
    defaults: Mapping[str, Mapping[str, Any]]
    grids: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]]
    ablations: Mapping[str, Mapping[str, Mapping[str, Any]]]
    new_article_days: int
    channel_slices: Mapping[str, str]
    r10_comparison: str
    query_chunk_size: int

    def ladder(self, channel: str) -> tuple[int, ...]:
        """The channel's quota ladder: quota_step, 2 x quota_step, ... up to its maximum."""
        maximum = self.max_cutoffs[channel]
        return tuple(range(self.quota_step, maximum + 1, self.quota_step))


def _int_mapping(raw: Mapping[str, Any], key: str, names: tuple[str, ...]) -> dict[str, int]:
    """A mapping of exactly `names` to positive integers."""
    section = get_mapping(raw, key, "recall_search")
    check_keys(section, set(names), f"recall_search.{key}")
    values = {name: get_int(section, name, f"recall_search.{key}") for name in names}
    for name, value in values.items():
        if value <= 0:
            raise ValueError(f"recall_search.{key}.{name} must be positive, got {value}")
    return values


def _grids(raw: Mapping[str, Any]) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """Every searched channel's axes and options, each option a mapping of fields."""
    section = get_mapping(raw, "grids", "recall_search")
    check_keys(section, set(SEARCHED), "recall_search.grids")
    grids: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for channel in SEARCHED:
        axes = get_mapping(section, channel, "recall_search.grids")
        if not axes:
            raise ValueError(f"recall_search.grids.{channel} has no axis")
        grids[channel] = {}
        for axis, options in axes.items():
            if not isinstance(options, Mapping) or not options:
                raise ValueError(f"recall_search.grids.{channel}.{axis} needs options")
            grids[channel][axis] = {name: dict(fields) for name, fields in options.items()}
    return grids


def parse_search_settings(raw: Mapping[str, Any]) -> SearchSettings:
    """Build the settings from the parsed YAML; every configuration is built once to check it.

    Raises:
        ValueError: If a key is missing or unknown, a value is out of range, or a
            configuration is not a valid channel config.
    """
    keys = {
        "folds", "reference_quotas", "quota_step", "max_cutoffs", "defaults", "grids",
        "ablations", "slices", "r10_comparison", "query_chunk_size",
    }  # fmt: skip
    check_keys(raw, keys, "recall_search")
    slices = get_mapping(raw, "slices", "recall_search")
    check_keys(slices, {"new_article_days", "channel_slices"}, "recall_search.slices")
    channel_slices = dict(get_mapping(slices, "channel_slices", "recall_search.slices"))
    settings = SearchSettings(
        folds=get_str_list(raw, "folds", "recall_search"),
        reference_quotas=_int_mapping(raw, "reference_quotas", ALL_CHANNELS),
        quota_step=get_int(raw, "quota_step", "recall_search"),
        max_cutoffs=_int_mapping(raw, "max_cutoffs", (R1, *SEARCHED)),
        defaults={
            channel: dict(get_mapping(get_mapping(raw, "defaults", "recall_search"), channel, ""))
            for channel in NEW_CHANNELS
        },
        grids=_grids(raw),
        ablations={
            channel: {name: dict(fields) for name, fields in ablations.items()}
            for channel, ablations in get_mapping(raw, "ablations", "recall_search").items()
        },
        new_article_days=get_int(slices, "new_article_days", "recall_search.slices"),
        channel_slices=channel_slices,
        r10_comparison=get_str(raw, "r10_comparison", "recall_search"),
        query_chunk_size=get_int(raw, "query_chunk_size", "recall_search"),
    )
    check_settings(settings)
    return settings


def check_settings(settings: SearchSettings) -> None:
    """The rules no single field shows; builds every configuration once.

    Raises:
        ValueError: If a week is not a D week, a maximum is not a multiple of the step, a
            channel slice is unknown, or a configuration is not valid.
    """
    if not settings.folds or any(not fold.startswith("D") for fold in settings.folds):
        raise ValueError(f"the search uses D weeks only, got {settings.folds}")
    if settings.quota_step <= 0:
        raise ValueError("recall_search.quota_step must be positive")
    for channel, maximum in settings.max_cutoffs.items():
        if maximum % settings.quota_step:
            raise ValueError(f"{channel}: maximum {maximum} is not a multiple of the step")
    for channel, name in settings.channel_slices.items():
        if channel not in NEW_CHANNELS or name not in SLICES:
            raise ValueError(f"recall_search.slices.channel_slices: {channel}: {name}")
    if settings.r10_comparison not in ALL_CHANNELS:
        raise ValueError(f"r10_comparison must be a v1 channel, got {settings.r10_comparison}")
    configurations = search_configurations(settings)
    names = [configuration.name for configuration in configurations]
    if len(set(names)) != len(names):
        raise ValueError("two configurations have the same name")
    for configuration in configurations:
        check_r8_decay(configuration)


def check_r8_decay(configuration: Configuration) -> None:
    """R8's affinity decay is a third of its window (the user's grid of 2026-12-03)."""
    config = configuration.config
    if isinstance(config, R8Config) and not math.isclose(
        config.history_tau_days, config.history_days / 3
    ):
        raise ValueError(f"{configuration.name}: history_tau_days must be history_days / 3")


def channel_config(
    settings: SearchSettings, channel: str, fields: Mapping[str, Any], name: str
) -> ChannelConfig:
    """The default with `fields` set and the quota at the maximum cutoff, checked."""
    raw = {**settings.defaults[channel], **fields, "quota": settings.max_cutoffs[channel]}
    return parse_channel_config(channel, raw, f"recall_search configuration {name}")


def grid_configurations(settings: SearchSettings, channel: str) -> list[Configuration]:
    """Every combination of one option per axis; the first options give the default."""
    axes = settings.grids[channel]
    points = itertools.product(*[[(axis, name) for name in axes[axis]] for axis in axes])
    found: list[Configuration] = []
    for index, point in enumerate(points):
        name = ".".join([channel, *[option for _, option in point]])
        fields: dict[str, Any] = {}
        for axis, option in point:
            fields.update(axes[axis][option])
        role = DEFAULT_ROLE if index == 0 else GRID_ROLE
        if channel == R6_CHANNEL:
            pool = fields.get("pool")
            if set(fields) != {"pool"} or pool not in R6_POOLS:
                raise ValueError(f"{name}: R6 options set only its pool, one of {R6_POOLS}")
            found.append(Configuration(name, channel, role, tuple(point), str(pool)))
            continue
        config = channel_config(settings, channel, fields, name)
        found.append(Configuration(name, channel, role, tuple(point), config))
    return found


def search_configurations(settings: SearchSettings) -> list[Configuration]:
    """Every configuration of the search: per channel the grid, then its ablations.

    Raises:
        ValueError: If the first grid point is not the default config.
    """
    found: list[Configuration] = []
    for channel in SEARCHED:
        grid = grid_configurations(settings, channel)
        if channel != R6_CHANNEL:
            default = channel_config(settings, channel, {}, f"{channel} default")
            if grid[0].config != default:
                raise ValueError(f"{channel}: the first option of every axis must be the default")
        found.extend(grid)
        for name, fields in settings.ablations.get(channel, {}).items():
            full = f"{channel}.{name}"
            config = channel_config(settings, channel, fields, full)
            found.append(Configuration(full, channel, ABLATION_ROLE, (), config))
    return found


def load_search_settings(path: Path) -> SearchSettings:
    """Read and check configs/v2/recall_search.yaml."""
    return parse_search_settings(load_yaml(path))


def default_of(configurations: list[Configuration], channel: str) -> Configuration:
    """The default configuration of a channel."""
    for configuration in configurations:
        if configuration.channel == channel and configuration.role == DEFAULT_ROLE:
            return configuration
    raise ValueError(f"no default configuration of {channel}")


def with_quota(config: ChannelConfig, quota: int) -> ChannelConfig:
    """The same config with another quota."""
    return replace(config, quota=quota)


R6_VECTORS_STEP = "r6_vectors"
R1_STEP = "r1_popularity"


def week_steps(settings: SearchSettings) -> list[str]:
    """Every step of one week, in order: R6's vectors, R1, then every configuration."""
    names = [configuration.name for configuration in search_configurations(settings)]
    return [R6_VECTORS_STEP, R1_STEP, *names]


def kept_steps(settings: SearchSettings) -> set[str]:
    """The steps whose outputs go to the kept state: R6's vectors, R1 and every default.

    The other configurations go to a scratch state; the selected ones are copied into
    the kept state after the evaluation, and the scratch state is deleted once its
    measurements are in results/ (the user's instruction of 2026-12-03).
    """
    defaults = {
        configuration.name
        for configuration in search_configurations(settings)
        if configuration.role == DEFAULT_ROLE
    }
    return {R6_VECTORS_STEP, R1_STEP, *defaults}


SCRATCH_FOLDER = "scratch"


def scratch_key(key: str) -> str:
    """Check the key of the scratch state of the search: "scratch/<name>".

    Raises:
        ValueError: If the key is not one plain name below scratch/.
    """
    parts = Path(key).parts
    if len(parts) != 2 or parts[0] != SCRATCH_FOLDER or parts[1] in ("", ".", ".."):
        raise ValueError(f"the scratch state of the search is scratch/<name>, got {key!r}")
    return key
