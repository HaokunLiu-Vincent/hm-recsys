"""The settings of the channels R7-R11 (v2-s2-m0; docs/proposal.md §5.3).

One frozen dataclass per channel. A configuration of the search (configs/v2/recall_search.yaml,
hmrec.recall_search) is a channel's defaults with some fields replaced; parse_channel_config
builds and checks one from a mapping. Every window is half-open and ends before the anchor:
[anchor - days, anchor).

This module imports neither polars, torch nor lightgbm.
"""

import math
from collections.abc import Mapping
from dataclasses import Field, dataclass, fields
from typing import Any

from hmrec.config import check_keys

R7 = "r7_coldstart"
R8 = "r8_category_pop"
R9 = "r9_content_active"
R10 = "r10_transition"
R11 = "r11_trending"
NEW_CHANNELS = (R7, R8, R9, R10, R11)

R7_POOLS = ("fresh", "relaxed")
R7_SCORERS = ("content", "tt_new", "hybrid")
R8_TAXONOMIES = ("product_type", "department", "hierarchical")
R10_KINDS = ("directed_next_week", "channel_directed", "swing")
R11_SIGNALS = ("momentum_3d", "accel_7d", "price_drop")
# The order in which R11 fills a customer's list (the user's grid of 2026-12-03): the
# reference always used index group, then age bucket, then global.
R11_PERSONALISATIONS = ("index_age_global", "age_global", "global")


@dataclass(frozen=True)
class R7Config:
    """R7 cold-start: new articles scored for the customer.

    Attributes:
        pool: "fresh" (first sale in [a - w_new_days, a)) or "relaxed" (at least one sale
            in [a - relaxed_window_days, a)).
        w_new_days: The launch window of the fresh pool (28 or 14).
        relaxed_window_days: The window of the relaxed pool (28).
        scorer: "content" (decayed history of CLIP and MiniLM vectors), "tt_new" (the R6
            vectors) or "hybrid" (the mean of the two per-query z-scores).
        history_length: The last L purchases of the content history (20).
        decay_tau_days: Time constant of the history's decay (30).
        image_weight, text_weight: The weights of the two cosines; they sum to 1.
        no_history_window_days, no_history_tau_days: The age-bucket velocity window and
            decay for customers without history (7 days, 3).
        quota: Candidates per query (the maximum cutoff when a file is written).
    """

    pool: str
    w_new_days: int
    relaxed_window_days: int
    scorer: str
    history_length: int
    decay_tau_days: float
    image_weight: float
    text_weight: float
    no_history_window_days: int
    no_history_tau_days: float
    quota: int


@dataclass(frozen=True)
class R8Config:
    """R8 category popularity: taxonomy affinity times within-group popularity.

    Attributes:
        taxonomy: "product_type", "department" or "hierarchical" (index group and
            product type, weighted by index_group_weight).
        price_kernel: The Gaussian on the log price ratio (hierarchical only).
        history_days, history_tau_days: The affinity window and its decay (a third of
            the window in the grid of 2026-12-03).
        pop_days, pop_tau_days: The recent popularity window and decay (7 days, 3).
        index_group_weight: The weight of the index group in the hierarchical arm (0.5).
        price_log_sigma: The width of the price kernel in natural-log units (0.5).
        quota: Candidates per query.
    """

    taxonomy: str
    price_kernel: bool
    history_days: int
    history_tau_days: float
    pop_days: int
    pop_tau_days: float
    index_group_weight: float
    price_log_sigma: float
    quota: int

    @property
    def article_columns(self) -> tuple[str, ...]:
        """The article columns of the taxonomy, the first one weighted by index_group_weight."""
        return {
            "product_type": ("product_type_no",),
            "department": ("department_no",),
            "hierarchical": ("index_group_no", "product_type_no"),
        }[self.taxonomy]


@dataclass(frozen=True)
class R9Config:
    """R9 active content: the R7 history encoder over the whole active pool A(a).

    Attributes:
        image_weight, text_weight: The weights of the two cosines; they sum to 1.
        decay_tau_days: Time constant of the history's decay (7 or 30).
        history_length: The last L purchases (20).
        quota: Candidates per query.
    """

    image_weight: float
    text_weight: float
    decay_tau_days: float
    history_length: int
    quota: int


@dataclass(frozen=True)
class R10Config:
    """R10 transitions: directed next-purchase edges, or Swing.

    Attributes:
        kind: "directed_next_week", "channel_directed" or "swing".
        lookback_days: The window of the graph and of the query seeds (60, 90 or 180).
        max_gap_days: A directed edge goes from a purchase to one 1..max_gap_days later (7).
        decay_tau_days: Decay of the later purchase (30).
        neighbors_per_seed: Neighbours kept per seed (250).
        same_channel_boost: The factor of an edge in the seed's sales channel (1.5).
        swing_alpha: Swing's smoothing (1).
        swing_max_users: Buyers per seed in Swing (32).
        swing_max_items: Active targets per buyer in Swing (64).
        quota: Candidates per query.
    """

    kind: str
    lookback_days: int
    max_gap_days: int
    decay_tau_days: float
    neighbors_per_seed: int
    same_channel_boost: float
    swing_alpha: float
    swing_max_users: int
    swing_max_items: int
    quota: int


@dataclass(frozen=True)
class R11Config:
    """R11 trending: articles sold in the last 28 days ranked by a short-window signal.

    Attributes:
        signal: "momentum_3d", "accel_7d" or "price_drop".
        personalisation: "index_age_global", "age_global" or "global" (R11_PERSONALISATIONS).
        window_days: The pool and the baseline rate (28).
        momentum_days, acceleration_days: The short windows (3 and 7; 7 is also the
            recent price window of price_drop).
        smooth: Added to the baseline rate per day (1).
        quota: Candidates per query.
    """

    signal: str
    personalisation: str
    window_days: int
    momentum_days: int
    acceleration_days: int
    smooth: float
    quota: int


ChannelConfig = R7Config | R8Config | R9Config | R10Config | R11Config
CONFIG_CLASSES: dict[str, type[ChannelConfig]] = {
    R7: R7Config,
    R8: R8Config,
    R9: R9Config,
    R10: R10Config,
    R11: R11Config,
}
CHOICES: dict[str, tuple[str, ...]] = {
    "pool": R7_POOLS,
    "scorer": R7_SCORERS,
    "taxonomy": R8_TAXONOMIES,
    "kind": R10_KINDS,
    "signal": R11_SIGNALS,
    "personalisation": R11_PERSONALISATIONS,
}


def field_kind(field: Field[Any]) -> type:
    """The class a dataclass field is annotated with (this module has no string annotations)."""
    if not isinstance(field.type, type):
        raise TypeError(f"field {field.name} is annotated with {field.type!r}, not a class")
    return field.type


def _typed(name: str, kind: type, value: Any, where: str) -> Any:
    """One field's value, checked against its annotated type (bool is not an int here)."""
    if kind is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{where}.{name} must be true or false, got {value!r}")
        return value
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where}.{name} must be an integer, got {value!r}")
        return value
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{where}.{name} must be a number, got {value!r}")
        return float(value)
    if not isinstance(value, str) or value not in CHOICES[name]:
        raise ValueError(f"{where}.{name} must be one of {CHOICES[name]}, got {value!r}")
    return value


def check_channel_config(channel: str, config: ChannelConfig, where: str) -> None:
    """The checks every channel shares: positive numbers and weights that sum to 1.

    Raises:
        ValueError: If a number is not finite and positive (a weight may be 0), if the
            two modality weights do not sum to 1, or a rule of one channel fails.
    """
    for field in fields(config):
        value = getattr(config, field.name)
        if field.name.endswith("_weight") or isinstance(value, bool | str):
            continue
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{where}.{field.name} must be finite and positive, got {value}")
    if isinstance(config, R7Config | R9Config):
        weights = (config.image_weight, config.text_weight)
        if min(weights) < 0 or not math.isclose(sum(weights), 1.0):
            raise ValueError(f"{where}: image_weight and text_weight must be >= 0 and sum to 1")
    if isinstance(config, R8Config):
        if config.price_kernel and config.taxonomy != "hierarchical":
            raise ValueError(f"{where}: the price kernel belongs to the hierarchical taxonomy")
        if not 0 <= config.index_group_weight <= 1:
            raise ValueError(f"{where}.index_group_weight must be in [0, 1]")
    if isinstance(config, R10Config) and (
        config.max_gap_days >= config.lookback_days
        or config.swing_max_users < 2
        or config.same_channel_boost < 1
    ):
        raise ValueError(
            f"{where}: need max_gap_days < lookback_days, swing_max_users >= 2 and "
            "same_channel_boost >= 1"
        )
    if isinstance(config, R11Config) and not (
        0 < config.momentum_days < config.acceleration_days <= config.window_days
    ):
        raise ValueError(f"{where}: need 0 < momentum_days < acceleration_days <= window_days")
    if channel != channel_of(config):
        raise ValueError(f"{where}: a {type(config).__name__} is not a {channel} config")


def channel_of(config: ChannelConfig) -> str:
    """The channel name of a config object."""
    for name, kind in CONFIG_CLASSES.items():
        if isinstance(config, kind):
            return name
    raise ValueError(f"not a channel config: {config!r}")


def parse_channel_config(channel: str, raw: Mapping[str, Any], where: str) -> ChannelConfig:
    """Build one channel's config from a mapping that names every field once.

    Raises:
        ValueError: For an unknown channel, a missing or unknown key, a wrong type or a
            value that check_channel_config refuses.
    """
    if channel not in CONFIG_CLASSES:
        raise ValueError(f"{where}: unknown channel {channel!r}; expected one of {NEW_CHANNELS}")
    kind = CONFIG_CLASSES[channel]
    check_keys(raw, {field.name for field in fields(kind)}, where)
    values = {
        field.name: _typed(field.name, field_kind(field), raw[field.name], where)
        for field in fields(kind)
    }
    config = kind(**values)
    check_channel_config(channel, config, where)
    return config
