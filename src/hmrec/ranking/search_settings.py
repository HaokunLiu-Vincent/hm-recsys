"""The settings of v2-s4-m1's search of the LightGBM ranker (docs/proposal.md §5.11).

configs/v2/ranking_search.yaml, committed before m1's first job and never extended after a
result. A run's configuration is a RunConfig; a stage's candidate is the incumbent's RunConfig
with the candidate's changes (dataclasses.replace), so every value a run does not name is the
incumbent's.

This module imports neither polars, torch nor lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

WHOLE_PANEL = "whole_panel"
GROUP_ORDER = ("f0", "f1", "f2", "f3")
STAGES = ("S1", "S2", "S2b", "S3", "S4")


@dataclass(frozen=True)
class RunConfig:
    """One configuration of the LightGBM ranker: the values m1's stages may change.

    Every other LightGBM parameter is v1's lock's (hmrec.ranker.v2_entry).

    Attributes:
        learning_rate: LightGBM's learning rate.
        max_trees: The trees each target's model is trained to.
        read_every: The step of the reading points (read_every, 2 x read_every, ... max_trees).
        num_leaves: Leaves per tree.
        min_data_in_leaf: Minimum training rows in a leaf.
        negatives: Negatives per positive of m0's samples, or None for the whole panel.
        groups: The wide table's groups read (configs/v2/ranking_columns.yaml), in order.
        zscore: True if S2b's within-query z-scores are added next to the raw columns.
        seed: LightGBM's seed (the bagging and feature-sampling draws).
    """

    learning_rate: float
    max_trees: int
    read_every: int
    num_leaves: int
    min_data_in_leaf: int
    negatives: int | None
    groups: tuple[str, ...]
    zscore: bool
    seed: int

    def __post_init__(self) -> None:
        """Check the trees and the groups.

        Raises:
            ValueError: If max_trees is not a positive multiple of read_every, or the groups
                are not a subset of f0-f3 in order starting with f0.
        """
        if self.read_every <= 0 or self.max_trees <= 0 or self.max_trees % self.read_every:
            raise ValueError(f"max_trees {self.max_trees} must be a positive multiple of "
                             f"read_every {self.read_every}")  # fmt: skip
        ordered = tuple(group for group in GROUP_ORDER if group in self.groups)
        if self.groups != ordered or not self.groups or self.groups[0] != "f0":
            raise ValueError(f"groups must start with f0 and follow {GROUP_ORDER}: {self.groups}")

    def points(self) -> list[int]:
        """The reading points: read_every, 2 x read_every, ..., max_trees."""
        return list(range(self.read_every, self.max_trees + 1, self.read_every))

    def plain(self) -> dict[str, Any]:
        """The configuration as plain values (for records)."""
        values = asdict(self)
        values["groups"] = list(self.groups)
        values["negatives"] = WHOLE_PANEL if self.negatives is None else self.negatives
        return values


@dataclass(frozen=True)
class Candidate:
    """A run of a stage: its name and what it changes in the incumbent's configuration.

    Attributes:
        name: The run's name (also its job's part), e.g. "S1-lr0p1".
        changes: RunConfig fields and their values.
    """

    name: str
    changes: Mapping[str, Any]

    def applied(self, incumbent: RunConfig) -> RunConfig:
        """The incumbent's configuration with this candidate's changes."""
        return replace(incumbent, **dict(self.changes))


@dataclass(frozen=True)
class StageSettings:
    """One stage of the search after S0.

    Attributes:
        name: S1, S2, S2b, S3 or S4.
        candidates: The candidates in the order that breaks ties.
        edges: The edge steps: S1 by "low" and "high", S3 by the winning candidate's name.
    """

    name: str
    candidates: tuple[Candidate, ...]
    edges: Mapping[str, Candidate]


@dataclass(frozen=True)
class MeasureSettings:
    """The statistic and the reading of the trees (configs/v2/ranking_search.yaml: measure)."""

    k: int
    slices: tuple[str, ...]
    trees_tolerance: float
    extension_factor: float
    about_equal: float
    prerank_check_tolerance: float


@dataclass(frozen=True)
class LightgbmSettings:
    """The machine, the categorical codes, the Dataset's added settings and the reference."""

    machine: str
    categorical: tuple[str, ...]
    data_random_seed: int
    push_rows: int
    reference: RunConfig


@dataclass(frozen=True)
class SearchSettings:
    """configs/v2/ranking_search.yaml.

    Attributes:
        milestone: v2-s4-m1.
        state: m1's kept state.
        ranking_state: m0's state (read only).
        targets: Target week -> its four training weeks.
        measure: The statistic.
        lightgbm: The LightGBM settings and the reference.
        seeds: S0's LightGBM seeds (the first is the reference's).
        stages: S1, S2, S2b, S3 and S4.
        zscore_columns: The continuous upstream scores S2b adds a z-score of.
        zscore_suffix: The suffix of an added column's name.
        combined: The name of S5's run.
        label_purpose: The purpose recorded with every read of a V week's labels.
        parallel_cpu_jobs: CPU jobs side by side.
        cap_usd: m1's cost cap.
    """

    milestone: str
    state: str
    ranking_state: str
    targets: Mapping[str, tuple[str, ...]]
    measure: MeasureSettings
    lightgbm: LightgbmSettings
    seeds: tuple[int, ...]
    stages: Mapping[str, StageSettings]
    zscore_columns: tuple[str, ...]
    zscore_suffix: str
    combined: str
    label_purpose: str
    parallel_cpu_jobs: int
    cap_usd: float

    def extension(self, config: RunConfig) -> RunConfig:
        """The configuration trained once more (rule B).

        extension_factor times the trees, rounded up to a multiple of the step.
        """
        steps = math.ceil(config.max_trees * self.measure.extension_factor / config.read_every)
        return replace(config, max_trees=steps * config.read_every)


RUN_FIELDS = {item.name for item in fields(RunConfig)}


def run_config(raw: Mapping[str, Any]) -> RunConfig:
    """A RunConfig from the reference's settings."""
    return RunConfig(
        learning_rate=float(raw["learning_rate"]), max_trees=int(raw["max_trees"]),
        read_every=int(raw["read_every"]), num_leaves=int(raw["num_leaves"]),
        min_data_in_leaf=int(raw["min_data_in_leaf"]), negatives=negatives(raw["negatives"]),
        groups=tuple(str(group) for group in raw["groups"]), zscore=False, seed=int(raw["seed"]),
    )  # fmt: skip


def negatives(value: Any) -> int | None:
    """Negatives per positive, or None for the whole panel.

    Raises:
        ValueError: For another text or a value below 1.
    """
    if value == WHOLE_PANEL:
        return None
    count = int(value)
    if count < 1:
        raise ValueError(f"negatives must be at least 1 or {WHOLE_PANEL}, got {value}")
    return count


def candidate(raw: Mapping[str, Any]) -> Candidate:
    """A candidate from its settings: its name and its changes.

    Raises:
        ValueError: If a change names no field of RunConfig.
    """
    changes: dict[str, Any] = {}
    for key, value in raw.items():
        if key == "name":
            continue
        if key not in RUN_FIELDS:
            raise ValueError(f"{raw['name']}: {key} is not a value a run may change")
        if key == "negatives":
            changes[key] = negatives(value)
        elif key == "groups":
            changes[key] = tuple(str(group) for group in value)
        else:
            changes[key] = value
    return Candidate(str(raw["name"]), changes)


def stage_settings(name: str, raw: Mapping[str, Any]) -> StageSettings:
    """One stage after S0 (S2b's one run sets the added z-scores)."""
    if name == "S2b":
        return StageSettings(name, (Candidate(str(raw["name"]), {"zscore": True}),), {})
    candidates = tuple(candidate(item) for item in raw["candidates"])
    edges = {str(key): candidate(value) for key, value in dict(raw.get("edges") or {}).items()}
    return StageSettings(name, candidates, edges)


def week_lists(raw: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """Target -> its four training weeks.

    Raises:
        ValueError: If a target does not have four training weeks.
    """
    targets = {str(week): tuple(str(item) for item in weeks) for week, weeks in raw.items()}
    for week, weeks in targets.items():
        if len(weeks) != 4 or week in weeks:
            raise ValueError(f"{week} must have four training weeks before it, got {weeks}")
    return targets


def measure_settings(raw: Mapping[str, Any]) -> MeasureSettings:
    """The measure's settings."""
    return MeasureSettings(
        k=int(raw["k"]), slices=tuple(str(name) for name in raw["slices"]),
        trees_tolerance=float(raw["trees_tolerance"]),
        extension_factor=float(raw["extension_factor"]), about_equal=float(raw["about_equal"]),
        prerank_check_tolerance=float(raw["prerank_check_tolerance"]),
    )  # fmt: skip


def load_search_settings(path: Path) -> SearchSettings:
    """configs/v2/ranking_search.yaml.

    Raises:
        ValueError: If a stage is missing or a value is not as expected.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    lightgbm = raw["lightgbm"]
    stages_raw = raw["stages"]
    stages = {name: stage_settings(name, stages_raw[name]) for name in STAGES}
    seeds = tuple(int(seed) for seed in stages_raw["S0"]["seeds"])
    reference = run_config(lightgbm["reference"])
    if not seeds or seeds[0] != reference.seed:
        raise ValueError(f"S0's first seed must be the reference's ({reference.seed}): {seeds}")
    return SearchSettings(
        milestone=str(raw["milestone"]), state=str(raw["state"]),
        ranking_state=str(raw["ranking_state"]), targets=week_lists(raw["targets"]),
        measure=measure_settings(raw["measure"]),
        lightgbm=LightgbmSettings(
            machine=str(lightgbm["machine"]),
            categorical=tuple(str(name) for name in lightgbm["categorical"]),
            data_random_seed=int(lightgbm["data_random_seed"]),
            push_rows=int(lightgbm["push_rows"]), reference=reference,
        ),
        seeds=seeds, stages=stages,
        zscore_columns=tuple(str(name) for name in stages_raw["S2b"]["zscore_columns"]),
        zscore_suffix=str(stages_raw["S2b"]["suffix"]), combined=str(stages_raw["S5"]["name"]),
        label_purpose=str(raw["labels"]["purpose"]),
        parallel_cpu_jobs=int(raw["parallel_cpu_jobs"]), cap_usd=float(raw["cap_usd"]),
    )  # fmt: skip
