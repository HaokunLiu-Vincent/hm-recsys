"""The settings of v2-s5-m3, the depth-1,500 follow-up (docs/proposal.md §5.16).

configs/v2/depth_followup.yaml, committed before m3's first job and never extended after a
result. ADDED AFTER THE T WEEKS WERE OPENED; ONE CONFIGURATION; REPORTED ONLY. The locks, the
frozen configs and the control's record tables are checked by their sha256 here, before anything
is read of them.

The checks of load_depth_settings encode the time rule and the design:

    - each target's window is the four weeks before it in the fold manifest, and the last T week
      (T4) is in no window (its label sets are read for the one evaluation only);
    - the panels are the targets and every week of their windows;
    - the control check's parts run at the control depth and wait only for one another, and
      every other part waits, through its `after` chain, for the control check (c-compare);
    - the T evaluation waits for the V evaluation;
    - the arm is the lock's seed 42 on T, and seed 42 is one of the V seeds.
    - the control check writes a state root of its own, next to m3's (check_states).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.data.folds import FoldManifest
from hmrec.final_test.settings import SIDES, Checked, check_committed, checked_files

T_PHASE = "T"
CONTROL_PREFIX = "c-"
CONTROL_GATE = "c-compare"
EVAL_V, EVAL_T = "eval-V", "eval-T"
LOCK_SEED = 42


@dataclass(frozen=True)
class DepthPart:
    """One part: one job.

    Attributes:
        name: The part's name.
        side: "torch", "lightgbm" or "plain": which side's module the job imports.
        weeks: The weeks it works on.
        depth: The pre-ranker's depth it runs at (the control depth for a control part).
        after: The parts that must be finished first.
    """

    name: str
    side: str
    weeks: tuple[str, ...]
    depth: int
    after: tuple[str, ...]

    @property
    def is_control(self) -> bool:
        """A part of the control check (its name starts with "c-")."""
        return self.name.startswith(CONTROL_PREFIX)


@dataclass(frozen=True)
class ControlRecord:
    """The control: the record, not a new run.

    Attributes:
        v_tables: The record tables of S2-f1 at 600 trees on V1-V4 (seeds 42, 43, 44).
        v_pooled: Seed -> the rounded pooled MAP@12 the task names (checked against the sums).
        t_table: m1's result table on T1-T4.
        t_pooled: Seed -> the rounded pooled MAP@12 of the LightGBM arm alone on T1-T4.
    """

    v_tables: tuple[Checked, ...]
    v_pooled: Mapping[int, float]
    t_table: Checked
    t_pooled: Mapping[int, float]


@dataclass(frozen=True)
class Readings:
    """The readings of configs/v2/depth_followup.yaml (fixed before any result).

    Attributes:
        helps_at_least: The least relative difference of "helps".
        weeks_higher_at_least: The weeks that must be higher for "helps".
        hurts_at_most: The largest relative difference of "hurts".
        noise_yardstick: S2-f1's seed spread on V1-V4 (reported, changes no reading).
        texts: "helps", "hurts", "otherwise" -> the text of the reading.
    """

    helps_at_least: float
    weeks_higher_at_least: int
    hurts_at_most: float
    noise_yardstick: float
    texts: Mapping[str, str]


@dataclass(frozen=True)
class DepthSettings:
    """configs/v2/depth_followup.yaml (see the module docstring)."""

    milestone: str
    label: str
    state: str
    read_states: Mapping[str, str]
    locks: tuple[Checked, ...]
    frozen_configs: tuple[Checked, ...]
    depth: int
    control_depth: int
    train_trees: int
    read_trees: int
    seeds: Mapping[str, tuple[int, ...]]
    targets: Mapping[str, tuple[str, ...]]
    windows: Mapping[str, tuple[str, ...]]
    panels: tuple[str, ...]
    control: ControlRecord
    control_target: str
    control_state: str
    control_tolerance: float
    slices: tuple[str, ...]
    new_article_days: int
    readings: Readings
    predictions: Mapping[str, tuple[float, float]]
    label_purposes: Mapping[str, str]
    parts: Mapping[str, DepthPart]
    machine: str
    threads: str
    parallel_cpu_jobs: int
    cap_usd: float

    def part(self, name: str) -> DepthPart:
        """The named part.

        Raises:
            ValueError: If the config names no such part.
        """
        if name not in self.parts:
            raise ValueError(f"configs/v2/depth_followup.yaml names no part {name!r}")
        return self.parts[name]

    def all_targets(self) -> tuple[str, ...]:
        """V1-V4, then T1-T4."""
        return (*self.targets["V"], *self.targets["T"])

    def seeds_of(self, week: str) -> tuple[int, ...]:
        """The seeds of a target: V1-V4's or T1-T4's."""
        return self.seeds["T"] if week in self.targets["T"] else self.seeds["V"]

    def depends_on(self, name: str, other: str) -> bool:
        """Whether part `name` waits, directly or through its chain of `after`, for `other`."""
        todo, seen = list(self.part(name).after), set()
        while todo:
            current = todo.pop()
            if current == other:
                return True
            if current not in seen:
                seen.add(current)
                todo.extend(self.part(current).after)
        return False


def read_parts(raw: Mapping[str, Any], depth: int) -> dict[str, DepthPart]:
    """The parts, in the config's order; a part without a depth runs at the arm's depth.

    Raises:
        ValueError: For an unknown side, or an `after` that names no part.
    """
    parts = {
        name: DepthPart(name, str(entry["side"]), tuple(str(week) for week in entry["weeks"]),
                        int(entry.get("depth", depth)),
                        tuple(str(other) for other in entry["after"]))
        for name, entry in raw.items()
    }  # fmt: skip
    for part in parts.values():
        if part.side not in SIDES:
            raise ValueError(f"part {part.name}: side {part.side!r} is not one of {SIDES}")
        unknown = [other for other in part.after if other not in parts]
        if unknown:
            raise ValueError(f"part {part.name} waits for unknown parts {unknown}")
    return parts


def read_control(raw: Mapping[str, Any]) -> ControlRecord:
    """The control's record tables and their rounded pooled values."""
    return ControlRecord(
        v_tables=checked_files(raw["V"]["tables"]),
        v_pooled={int(seed): float(value) for seed, value in raw["V"]["pooled"].items()},
        t_table=checked_files([raw["T"]["table"]])[0],
        t_pooled={int(seed): float(value) for seed, value in raw["T"]["pooled"].items()},
    )


def read_readings(raw: Mapping[str, Any]) -> Readings:
    """The readings block."""
    return Readings(
        helps_at_least=float(raw["helps"]["at_least"]),
        weeks_higher_at_least=int(raw["helps"]["weeks_higher_at_least"]),
        hurts_at_most=float(raw["hurts"]["at_most"]),
        noise_yardstick=float(raw["noise_yardstick"]),
        texts={key: str(raw[key]["text"]) for key in ("helps", "hurts", "otherwise")},
    )


def parse_settings(raw: Mapping[str, Any]) -> DepthSettings:
    """The settings as written (checked by check_depth_settings)."""
    arm, check = raw["arm"], raw["control_check"]
    depth = int(arm["depth"])
    predictions = {str(key): (float(value["low"]), float(value["high"]))
                   for key, value in raw["predictions"].items() if key != "author"}  # fmt: skip
    return DepthSettings(
        milestone=str(raw["milestone"]), label=str(raw["label"]), state=str(raw["state"]),
        read_states={str(k): str(v) for k, v in raw["read_states"].items()},
        locks=checked_files(raw["locks"]), frozen_configs=checked_files(raw["frozen_configs"]),
        depth=depth, control_depth=int(arm["control_depth"]),
        train_trees=int(arm["ranker"]["train_trees"]),
        read_trees=int(arm["ranker"]["read_trees"]),
        seeds={str(k): tuple(int(s) for s in v) for k, v in arm["ranker"]["seeds"].items()},
        targets={str(k): tuple(str(w) for w in v) for k, v in raw["targets"].items()},
        windows={str(k): tuple(str(w) for w in v) for k, v in raw["windows"].items()},
        panels=tuple(str(week) for week in raw["panels"]),
        control=read_control(raw["control"]), control_target=str(check["target"]),
        control_state=str(check["state"]),
        control_tolerance=float(check["tolerance_map_sum"]),
        slices=tuple(str(name) for name in raw["measure"]["slices"]),
        new_article_days=int(raw["measure"]["new_article_days"]),
        readings=read_readings(raw["readings"]), predictions=predictions,
        label_purposes={str(k): str(v["purpose"]) for k, v in raw["labels"].items()},
        parts=read_parts(raw["parts"], depth), machine=str(raw["machine"]),
        threads=str(raw["threads"]), parallel_cpu_jobs=int(raw["parallel_cpu_jobs"]),
        cap_usd=float(raw["cap_usd"]),
    )  # fmt: skip


def check_windows(settings: DepthSettings, manifest: FoldManifest) -> None:
    """Each window is the four weeks before its target; the last T week is in no window.

    Raises:
        ValueError: Otherwise.
    """
    names = [fold.name for fold in manifest.folds]
    if tuple(settings.windows) != settings.all_targets():
        raise ValueError(f"the windows name {tuple(settings.windows)}, "
                         f"not {settings.all_targets()}")  # fmt: skip
    for target, window in settings.windows.items():
        position = names.index(target)
        if len(window) != 4 or window != tuple(names[position - 4 : position]):
            raise ValueError(f"{target}: the window {window} is not the four weeks before it")
    t_weeks = [name for name in names if manifest.get(name).phase == T_PHASE]
    if settings.targets["T"] != tuple(t_weeks):
        raise ValueError(f"the T targets {settings.targets['T']} are not the T weeks {t_weeks}")
    if any(t_weeks[-1] in window for window in settings.windows.values()):
        raise ValueError(
            f"{t_weeks[-1]} may be in no window: its labels are read once, to evaluate"
        )
    in_windows = {week for window in settings.windows.values() for week in window}
    expected = tuple(name for name in names if name in in_windows | set(settings.all_targets()))
    if settings.panels != expected:
        raise ValueError(f"the panels {settings.panels} are not the targets and windows {expected}")


def check_parts(settings: DepthSettings) -> None:
    """The control check comes first, and V is evaluated before T.

    Raises:
        ValueError: Otherwise.
    """
    for part in settings.parts.values():
        if part.is_control:
            outside = [other for other in part.after if not other.startswith(CONTROL_PREFIX)]
            if part.depth != settings.control_depth or outside:
                raise ValueError(f"control part {part.name}: depth {part.depth}, waits for "
                                 f"{list(part.after)}")  # fmt: skip
        elif part.depth != settings.depth or not settings.depends_on(part.name, CONTROL_GATE):
            raise ValueError(f"part {part.name} must run at {settings.depth} after {CONTROL_GATE}")
    if not settings.depends_on(EVAL_T, EVAL_V):
        raise ValueError(f"{EVAL_T} must wait for {EVAL_V}")


def check_arm(settings: DepthSettings) -> None:
    """The depths, the trees and the seeds are the design's.

    Raises:
        ValueError: Otherwise.
    """
    if not settings.control_depth < settings.depth:
        raise ValueError(f"the depth {settings.depth} must be deeper than {settings.control_depth}")
    if settings.read_trees > settings.train_trees:
        raise ValueError("the LightGBM arm is read at more trees than it is trained")
    if settings.seeds["T"] != (LOCK_SEED,) or LOCK_SEED not in settings.seeds["V"]:
        raise ValueError(f"the seeds {dict(settings.seeds)} must be ({LOCK_SEED},) on T and "
                         f"hold {LOCK_SEED} on V")  # fmt: skip


def check_states(settings: DepthSettings) -> None:
    """m3's state and the control check's are two different state roots of one folder.

    A state root lies directly in states/ or scratch/ (hmrec.v2_runtime.require_v2_state_root),
    so the control check's outputs cannot be a folder inside m3's state.

    Raises:
        ValueError: Otherwise, or if a read state is one of the two.
    """
    main, control = Path(settings.state).parts, Path(settings.control_state).parts
    if len(main) != 2 or len(control) != 2 or main[0] != control[0] or main == control:
        raise ValueError(f"the control state {settings.control_state} must be a state root next "
                         f"to {settings.state}")  # fmt: skip
    written = {settings.state, settings.control_state}
    if written & set(settings.read_states.values()):
        raise ValueError(f"m3 reads no state it writes: {sorted(written)}")


def check_depth_settings(
    settings: DepthSettings, manifest: FoldManifest, project_root: Path
) -> None:
    """Every check of the module docstring, and the sha256 of every checked file."""
    check_states(settings)
    check_committed(project_root, settings.locks)
    check_committed(project_root, settings.frozen_configs)
    check_committed(project_root, (*settings.control.v_tables, settings.control.t_table))
    check_windows(settings, manifest)
    check_parts(settings)
    check_arm(settings)


def load_depth_settings(path: Path, manifest: FoldManifest, project_root: Path) -> DepthSettings:
    """Read and check configs/v2/depth_followup.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = parse_settings(raw)
    check_depth_settings(settings, manifest, project_root)
    return settings
