"""The settings of v2-s3-m1's search (docs/proposal.md §5.8): configs/v2/preranking_search.yaml.

The search is committed before any learned arm is evaluated; every run of it is named by this
file or derived from it by hmrec.preranking.search_plan. See the file's comments for the rule,
the stages and the source of every default.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.preranking.settings import names, positive_int

# Phase 1's time-only runs (configs/v2/preranking_search.yaml: timing), by their job names.
TIME_LIGHTGBM, TIME_COLD_MLP = "time-lightgbm", "time-cold_mlp"
# Added after them (2026-12-06): the reads from local copies on each machine type, and
# LightGBM's incumbent with other fixed parameters (time only).
TIME_READ_LIGHTGBM, TIME_READ_COLD_MLP = "time-read-lightgbm", "time-read-cold_mlp"
# Added on the user's instruction of 2026-12-06: LightGBM's histogram modes and its scoring in
# blocks of a run's reading step.
TIME_MODE_LIGHTGBM = "time-mode-lightgbm"
TIME_RUNS = (TIME_LIGHTGBM, TIME_COLD_MLP, TIME_READ_LIGHTGBM, TIME_READ_COLD_MLP,
             TIME_MODE_LIGHTGBM)  # fmt: skip
# cold_mlp.after_c1: C2-C5 wait for the user's decision, or continue; or (the user's decision
# of 2026-12-07) C1's default is the COLD-MLP's final configuration and C2-C5 are not run.
WAIT, CONTINUE, DEFAULT = "wait", "continue", "default"


@dataclass(frozen=True)
class Edges:
    """The edge steps of a grid: outward from its lowest value (down) and its highest (up)."""

    down: tuple[float, ...]
    up: tuple[float, ...]


@dataclass(frozen=True)
class RateCurve:
    """One learning rate of L1: trained to max_trees and read every read_every trees."""

    rate: float
    max_trees: int
    read_every: int


@dataclass(frozen=True)
class LgbDefaults:
    """LightGBM's incumbent at the start of the search."""

    objective: str
    learning_rate: float
    num_leaves: int
    min_data_in_leaf: int
    negatives_per_positive: int
    groups: tuple[str, ...]
    categorical: tuple[str, ...]


@dataclass(frozen=True)
class LgbStages:
    """L1-L7 (see the config)."""

    rates: tuple[RateCurve, ...]
    groups: tuple[str, ...]
    objective: str
    leaves: tuple[int, ...]
    leaves_edges: Edges
    min_data: tuple[int, ...]
    min_data_edges: Edges
    negatives: tuple[int, ...]
    negatives_edges: Edges
    draw_weeks: tuple[str, ...]
    ablation: bool


@dataclass(frozen=True)
class LgbSearch:
    """The LightGBM part of the search."""

    machine: str
    defaults: LgbDefaults
    fixed: dict[str, Any]
    push_rows: int
    stages: LgbStages


@dataclass(frozen=True)
class ColdDefaults:
    """The COLD-MLP's incumbent at the start (the reference settings of m0)."""

    learning_rate: float
    hidden_dims: tuple[int, ...]
    listwise_weight: float
    epochs: int
    seed: int
    negatives_per_positive: int


@dataclass(frozen=True)
class ColdStages:
    """C2-C4 (see the config)."""

    rates: tuple[float, ...]
    rate_edges: Edges
    refine: bool
    hidden: tuple[tuple[int, ...], ...]
    listwise: tuple[float, ...]
    listwise_conditional: float
    listwise_between: tuple[float, float]


@dataclass(frozen=True)
class ColdSearch:
    """The COLD-MLP part of the search (and the linear baseline's machine)."""

    machine: str
    defaults: ColdDefaults
    seeds: tuple[int, ...]
    stages: ColdStages
    final_epochs: int
    prepare_block_rows: int
    after_c1: str


@dataclass(frozen=True)
class MeasureSettings:
    """The selection's measure and the final configurations' measures."""

    depth: int
    k: int
    final_depths: tuple[int, ...]
    final_ks: tuple[int, ...]
    r6_check_tolerance: float


@dataclass(frozen=True)
class LgbVariant:
    """A time-only variant: the incumbent with the given changes (None keeps the incumbent's).

    `fixed` replaces fixed parameters of LightGBM (empty for the first variants).
    """

    name: str
    objective: str | None
    num_leaves: int | None
    groups: tuple[str, ...] | None
    negatives: int | None
    fixed: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class TimingRuns:
    """Phase 1's time-only runs (see the config)."""

    target: str
    trees: int
    variants: tuple[LgbVariant, ...]
    predict_block: int
    linear_epochs: int
    fixed_variants: tuple[LgbVariant, ...]
    modes: tuple[LgbVariant, ...]
    predict_trees: int
    predict_blocks: tuple[int, ...]


@dataclass(frozen=True)
class AddedRun:
    """A LightGBM run added after results were seen (outside the search; it selects nothing)."""

    name: str
    groups: tuple[str, ...]
    objective: str
    num_leaves: int
    min_data_in_leaf: int
    negatives_per_positive: int
    learning_rate: float
    max_trees: int
    read_every: int


@dataclass(frozen=True)
class SearchSettings:
    """configs/v2/preranking_search.yaml."""

    state: str
    prerank_state: str
    targets: dict[str, tuple[str, ...]]
    measure: MeasureSettings
    lightgbm: LgbSearch
    cold_mlp: ColdSearch
    arms: tuple[str, ...]
    timing: TimingRuns
    cap_usd: float
    added: tuple[AddedRun, ...] = ()

    def training_weeks(self, target: str) -> tuple[str, ...]:
        """The four weeks a model that predicts `target` is trained on.

        Raises:
            KeyError: If the target is not one of the search's.
        """
        return self.targets[target]


def edges(raw: Mapping[str, Any]) -> Edges:
    """An `edges` mapping (down and up lists)."""
    return Edges(tuple(float(v) for v in raw["down"]), tuple(float(v) for v in raw["up"]))


def lgb_search(raw: Mapping[str, Any]) -> LgbSearch:
    """The lightgbm section."""
    defaults, stages = raw["defaults"], raw["stages"]
    return LgbSearch(
        machine=str(raw["machine"]),
        defaults=LgbDefaults(
            str(defaults["objective"]), float(defaults["learning_rate"]),
            positive_int(defaults, "num_leaves"), positive_int(defaults, "min_data_in_leaf"),
            positive_int(defaults, "negatives_per_positive"), names(defaults["groups"]),
            names(defaults["categorical"]),
        ),
        fixed=dict(raw["fixed"]), push_rows=positive_int(raw, "push_rows"),
        stages=LgbStages(
            rates=tuple(RateCurve(float(item["rate"]), positive_int(item, "max_trees"),
                                  positive_int(item, "read_every"))
                        for item in stages["L1"]["learning_rates"]),
            groups=names(stages["L2"]["groups"]), objective=str(stages["L3"]["objective"]),
            leaves=tuple(int(v) for v in stages["L4"]["values"]),
            leaves_edges=edges(stages["L4"]["edges"]),
            min_data=tuple(int(v) for v in stages["L5"]["values"]),
            min_data_edges=edges(stages["L5"]["edges"]),
            negatives=tuple(int(v) for v in stages["L6"]["values"]),
            negatives_edges=edges(stages["L6"]["edges"]),
            draw_weeks=names(stages["L6"]["draw_weeks"]), ablation=bool(stages["L7"]["ablation"]),
        ),
    )  # fmt: skip


def cold_search(raw: Mapping[str, Any]) -> ColdSearch:
    """The cold_mlp section."""
    defaults, stages = raw["defaults"], raw["stages"]
    conditional = stages["C4"]["conditional"]
    between = tuple(float(v) for v in conditional["between"])
    if len(between) != 2:
        raise ValueError(f"C4's conditional value is between two weights, got {between}")
    return ColdSearch(
        machine=str(raw["machine"]),
        defaults=ColdDefaults(
            float(defaults["learning_rate"]), tuple(int(v) for v in defaults["hidden_dims"]),
            float(defaults["listwise_weight"]), positive_int(defaults, "epochs"),
            int(defaults["seed"]), positive_int(defaults, "negatives_per_positive"),
        ),
        seeds=tuple(int(v) for v in raw["seeds"]),
        stages=ColdStages(
            rates=tuple(float(v) for v in stages["C2"]["values"]),
            rate_edges=edges(stages["C2"]["edges"]), refine=bool(stages["C2"]["refine"]),
            hidden=tuple(tuple(int(v) for v in dims) for dims in stages["C3"]["values"]),
            listwise=tuple(float(v) for v in stages["C4"]["values"]),
            listwise_conditional=float(conditional["value"]),
            listwise_between=(between[0], between[1]),
        ),
        final_epochs=positive_int(raw, "final_epochs"),
        prepare_block_rows=positive_int(raw, "prepare_block_rows"),
        after_c1=gate(raw["after_c1"]),
    )  # fmt: skip


def gate(value: object) -> str:
    """cold_mlp.after_c1: wait, continue or default.

    Raises:
        ValueError: For any other value.
    """
    if value not in (WAIT, CONTINUE, DEFAULT):
        raise ValueError(f"cold_mlp.after_c1 is {WAIT}, {CONTINUE} or {DEFAULT}, not {value!r}")
    return str(value)


def timing_runs(raw: Mapping[str, Any]) -> TimingRuns:
    """The timing section."""
    variants = []
    for item in raw["lightgbm_variants"]:
        groups = item.get("groups")
        variants.append(LgbVariant(
            str(item["name"]), item.get("objective"), item.get("num_leaves"),
            None if groups is None else names(groups), item.get("negatives"),
        ))  # fmt: skip
    fixed, modes = (
        tuple(LgbVariant(str(item["name"]), None, None, None, None,
                         tuple(sorted(dict(item["fixed"]).items())))
              for item in raw[key])
        for key in ("lightgbm_fixed_variants", "lightgbm_modes")
    )  # fmt: skip
    blocks = tuple(int(value) for value in raw["predict_blocks"])
    trees = positive_int(raw, "predict_trees")
    if any(block <= 0 or trees % block for block in blocks):
        raise ValueError(f"every block of {blocks} must divide predict_trees {trees}")
    return TimingRuns(
        str(raw["target"]), positive_int(raw, "trees"), tuple(variants),
        positive_int(raw, "predict_block"), positive_int(raw, "linear_epochs"), fixed, modes,
        trees, blocks,
    )  # fmt: skip


def added_runs(raw: Sequence[Mapping[str, Any]]) -> tuple[AddedRun, ...]:
    """The added_lightgbm section.

    Raises:
        ValueError: If a run's reading step does not divide its trees.
    """
    runs = tuple(
        AddedRun(
            str(item["name"]), names(item["groups"]), str(item["objective"]),
            positive_int(item, "num_leaves"), positive_int(item, "min_data_in_leaf"),
            positive_int(item, "negatives_per_positive"), float(item["learning_rate"]),
            positive_int(item, "max_trees"), positive_int(item, "read_every"),
        )
        for item in raw
    )  # fmt: skip
    if any(run.max_trees % run.read_every for run in runs):
        raise ValueError("an added run's reading step must divide its trees")
    return runs


def check_settings(settings: SearchSettings, sample_weeks: Sequence[str]) -> None:
    """The targets are F weeks trained on four earlier sample weeks; the first seed is 42's role.

    Args:
        settings: The search.
        sample_weeks: The weeks m0 wrote samples for (configs/v2/preranking.yaml).

    Raises:
        ValueError: If a target's training weeks are not four sample weeks, the target is one
            of them, a reading step does not divide its trees, or the seeds do not start with
            the default's seed.
    """
    for target, weeks in settings.targets.items():
        if len(weeks) != 4 or target in weeks or not set(weeks) <= set(sample_weeks):
            raise ValueError(f"{target} must be trained on four sample weeks other than itself")
    for curve in settings.lightgbm.stages.rates:
        if curve.max_trees % curve.read_every:
            raise ValueError(f"rate {curve.rate}: {curve.read_every} does not divide its trees")
    cold = settings.cold_mlp
    if cold.seeds[0] != cold.defaults.seed or cold.final_epochs <= cold.defaults.epochs:
        raise ValueError("the first seed is the default's and the final epochs exceed its own")


def load_search_settings(path: Path, sample_weeks: Sequence[str]) -> SearchSettings:
    """Read configs/v2/preranking_search.yaml and check it (check_settings)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    measure = raw["measure"]
    settings = SearchSettings(
        state=str(raw["state"]), prerank_state=str(raw["prerank_state"]),
        targets={str(target): names(weeks) for target, weeks in raw["targets"].items()},
        measure=MeasureSettings(
            positive_int(measure, "depth"), positive_int(measure, "k"),
            tuple(int(v) for v in measure["final_depths"]),
            tuple(int(v) for v in measure["final_ks"]), float(measure["r6_check_tolerance"]),
        ),
        lightgbm=lgb_search(raw["lightgbm"]), cold_mlp=cold_search(raw["cold_mlp"]),
        arms=names(raw["arms"]), timing=timing_runs(raw["timing"]),
        cap_usd=float(raw["cap_usd"]), added=added_runs(raw.get("added_lightgbm", [])),
    )  # fmt: skip
    check_settings(settings, sample_weeks)
    return settings
