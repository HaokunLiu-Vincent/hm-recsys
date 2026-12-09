"""The settings of v2-s5-m0: the stage-5 path, its rehearsal, the frozen predictions (§5.14).

configs/v2/final_test.yaml (docs/proposal.md §5.14), committed before m0's first job and never
extended after a result. The three locks and the configs of stages 3 and 4 whose code the path
runs are checked by their sha256 here, before anything is read of them.

The checks of load_final_test_settings encode the time rule: each target's window is the four
weeks before it in the fold manifest, no window holds a week on or after its target, T4 is in no
window (its label sets are never read), and every part of a T week waits, through its `after`
chain, for the rehearsal of the evaluation (r-eval).

This module imports neither polars, torch nor lightgbm.
"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.data.folds import FoldManifest

T_PHASE, V_PHASE = "T", "V"
SIDES = ("torch", "lightgbm", "plain")
MACHINES = ("cpu", "gpu")
REHEARSAL_GATE_PART = "r-eval"
ORDERS = ("blend", "lightgbm", "dcnv2", "prerank", "rrf")


@dataclass(frozen=True)
class Checked:
    """A committed file the path relies on, with its sha256."""

    path: str
    sha256: str


@dataclass(frozen=True)
class ChainPlan:
    """One chain of T1-T4: its start (in a read state), the week it predicts, its updates.

    Attributes:
        start: "<read state's name>/<path in that state>" of the start model.
        start_predicts: The week the start model predicts (its record must say so).
        update_weeks: The weeks it updates on, in order.
    """

    start: str
    start_predicts: str
    update_weeks: tuple[str, ...]


@dataclass(frozen=True)
class ChainRehearsal:
    """The rehearsal of one chain's update (the user's addition 2 of 2026-12-09).

    Attributes:
        start: The kept model that predicts the update's week ("<state name>/<path>").
        update_week: The week of the rehearsed update (V3).
        compare_with: The kept model after that update ("<state name>/<path>").
        recall_quota: R6 only: the lock's quota of the compared list.
        recall_relative_tolerance: R6 only: the recall's relative tolerance.
        min_correlation: R12 only: the least Pearson correlation of seq_dot.
        max_mean_abs_difference: R12 only: the mean absolute difference over the mean
            absolute value, at most.
    """

    start: str
    update_week: str
    compare_with: str
    recall_quota: int = 0
    recall_relative_tolerance: float = 0.0
    min_correlation: float = 0.0
    max_mean_abs_difference: float = 0.0


@dataclass(frozen=True)
class Tolerances:
    """The relative tolerances of the rehearsal's comparisons that are not exact."""

    r5_recall: float
    float_sums: float
    sums_if_inputs_differ: float
    gpu_sums: float


@dataclass(frozen=True)
class Part:
    """One part: one job.

    Attributes:
        name: The part's name.
        side: "torch", "lightgbm" or "plain": which side's module the job imports.
        machine: "cpu" or "gpu".
        weeks: The weeks it works on (none for a chain of T1-T4).
        after: The parts that must be finished first.
    """

    name: str
    side: str
    machine: str
    weeks: tuple[str, ...]
    after: tuple[str, ...]

    @property
    def is_rehearsal(self) -> bool:
        """A part of the rehearsal on V4 (its name starts with "r-")."""
        return self.name.startswith("r-")


@dataclass(frozen=True)
class FinalTestSettings:
    """configs/v2/final_test.yaml."""

    milestone: str
    state: str
    read_states: Mapping[str, str]
    locks: tuple[Checked, ...]
    sources: tuple[Checked, ...]
    rehearsal_week: str
    targets: tuple[str, ...]
    windows: Mapping[str, tuple[str, ...]]
    chains: Mapping[str, ChainPlan]
    chain_rehearsals: Mapping[str, ChainRehearsal]
    lightgbm_train_trees: int
    lightgbm_read_trees: int
    lightgbm_seed: int
    dcnv2_seed: int
    orders: tuple[str, ...]
    top_k: int
    blind_t_records: bool
    tolerances: Tolerances
    t_table_stops: tuple[str, ...]
    parts: Mapping[str, Part]
    machine: str
    gpu_machine: str
    parallel_cpu_jobs: int
    parallel_gpu_jobs: int
    labels_purposes: Mapping[str, str]
    cap_usd: float

    def part(self, name: str) -> Part:
        """The named part.

        Raises:
            ValueError: If the config names no such part.
        """
        if name not in self.parts:
            raise ValueError(f"configs/v2/final_test.yaml names no part {name!r}")
        return self.parts[name]

    def machine_type(self, part: Part) -> str:
        """The machine type of a part's job."""
        return self.gpu_machine if part.machine == "gpu" else self.machine

    def weeks_with_samples(self) -> tuple[str, ...]:
        """The weeks whose samples m0 builds.

        The rehearsal's week and every week of a window that is a target of m0 (T1-T3; never
        T4, which no window holds).
        """
        in_windows = {week for window in self.windows.values() for week in window}
        later = [week for week in self.targets if week in in_windows]
        return (self.rehearsal_week, *later)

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


def file_sha256(path: Path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_committed(project_root: Path, files: tuple[Checked, ...]) -> None:
    """Every named file has its recorded sha256.

    Raises:
        ValueError: If one differs (a lock or a config changed after phase 1).
    """
    for item in files:
        found = file_sha256(project_root / item.path)
        if found != item.sha256:
            raise ValueError(f"{item.path}: sha256 {found}, configs/v2/final_test.yaml "
                             f"records {item.sha256}")  # fmt: skip


def checked_files(raw: Any) -> tuple[Checked, ...]:
    """The list of {path, sha256} of the config."""
    return tuple(Checked(str(item["path"]), str(item["sha256"])) for item in raw)


def read_parts(raw: Mapping[str, Any]) -> dict[str, Part]:
    """The parts, in the config's order.

    Raises:
        ValueError: For an unknown side or machine, or an `after` that names no part.
    """
    parts = {
        name: Part(name, str(entry["side"]), str(entry["machine"]),
                   tuple(str(week) for week in entry.get("weeks", [])),
                   tuple(str(other) for other in entry["after"]))
        for name, entry in raw.items()
    }  # fmt: skip
    for part in parts.values():
        if part.side not in SIDES or part.machine not in MACHINES:
            raise ValueError(f"part {part.name}: side {part.side!r}, machine {part.machine!r}")
        unknown = [other for other in part.after if other not in parts]
        if unknown:
            raise ValueError(f"part {part.name} waits for unknown parts {unknown}")
    return parts


def read_chain_rehearsals(raw: Mapping[str, Any]) -> dict[str, ChainRehearsal]:
    """The rehearsal of each chain's update."""
    out = {}
    for chain, entry in raw.items():
        out[chain] = ChainRehearsal(
            start=str(entry["start"]), update_week=str(entry["update_week"]),
            compare_with=str(entry["compare_with"]),
            recall_quota=int(entry.get("recall_quota", 0)),
            recall_relative_tolerance=float(entry.get("recall_relative_tolerance", 0.0)),
            min_correlation=float(entry.get("min_correlation", 0.0)),
            max_mean_abs_difference=float(entry.get("max_mean_abs_difference", 0.0)),
        )  # fmt: skip
    return out


def parse_settings(raw: Mapping[str, Any]) -> FinalTestSettings:
    """The settings as written (checked by check_final_test_settings)."""
    model, rehearsal = raw["model"], raw["rehearsal"]
    return FinalTestSettings(
        milestone=str(raw["milestone"]), state=str(raw["state"]),
        read_states={str(k): str(v) for k, v in raw["read_states"].items()},
        locks=checked_files(raw["locks"]), sources=checked_files(raw["sources"]),
        rehearsal_week=str(raw["rehearsal_week"]),
        targets=tuple(str(week) for week in raw["targets"]),
        windows={str(k): tuple(str(w) for w in v) for k, v in raw["windows"].items()},
        chains={str(name): ChainPlan(str(entry["start"]), str(entry["start_predicts"]),
                                     tuple(str(w) for w in entry["update_weeks"]))
                for name, entry in raw["chains"].items()},
        chain_rehearsals=read_chain_rehearsals(rehearsal["chains"]),
        lightgbm_train_trees=int(model["lightgbm"]["train_trees"]),
        lightgbm_read_trees=int(model["lightgbm"]["read_trees"]),
        lightgbm_seed=int(model["lightgbm"]["seed"]), dcnv2_seed=int(model["dcnv2"]["seed"]),
        orders=tuple(str(name) for name in raw["orders"]), top_k=int(raw["top_k"]),
        blind_t_records=bool(raw["blind_t_records"]),
        tolerances=Tolerances(**{k: float(v) for k, v in rehearsal["tolerances"].items()}),
        t_table_stops=tuple(str(item) for item in raw["t_table"]["stop_if"]),
        parts=read_parts(raw["parts"]), machine=str(raw["machine"]),
        gpu_machine=str(raw["gpu_machine"]), parallel_cpu_jobs=int(raw["parallel_cpu_jobs"]),
        parallel_gpu_jobs=int(raw["parallel_gpu_jobs"]),
        labels_purposes={str(k): str(v) for k, v in raw["labels_purposes"].items()},
        cap_usd=float(raw["cap_usd"]),
    )  # fmt: skip


def check_windows(settings: FinalTestSettings, manifest: FoldManifest) -> None:
    """Each window is the four weeks before its target, and T4 is in no window.

    Raises:
        ValueError: Otherwise.
    """
    names = [fold.name for fold in manifest.folds]
    expected_targets = (settings.rehearsal_week, *settings.targets)
    if tuple(settings.windows) != expected_targets:
        raise ValueError(f"the windows name {tuple(settings.windows)}, not {expected_targets}")
    for target, window in settings.windows.items():
        position = names.index(target)
        if window != tuple(names[position - len(window) : position]) or len(window) != 4:
            raise ValueError(f"{target}: the window {window} is not the four weeks before it")
    last_t = [name for name in names if manifest.get(name).phase == T_PHASE][-1]
    if any(last_t in window for window in settings.windows.values()):
        raise ValueError(f"{last_t} may be in no window: its label sets are never read")


def check_weeks(settings: FinalTestSettings, manifest: FoldManifest) -> None:
    """The rehearsal week is a V week, the targets are the T weeks in order.

    Raises:
        ValueError: Otherwise.
    """
    if manifest.get(settings.rehearsal_week).phase != V_PHASE:
        raise ValueError(f"the rehearsal week {settings.rehearsal_week} is not a V week")
    t_weeks = tuple(fold.name for fold in manifest.folds if fold.phase == T_PHASE)
    if settings.targets != t_weeks:
        raise ValueError(f"the targets {settings.targets} are not the T weeks {t_weeks}")


def check_chains(settings: FinalTestSettings, manifest: FoldManifest) -> None:
    """Each chain updates on the week before each target, starting from the rehearsal week.

    Raises:
        ValueError: Otherwise.
    """
    names = [fold.name for fold in manifest.folds]
    expected = tuple(names[names.index(target) - 1] for target in settings.targets)
    for name, chain in settings.chains.items():
        if chain.update_weeks != expected or chain.start_predicts != expected[0]:
            raise ValueError(f"chain {name}: updates {chain.update_weeks} from a model of "
                             f"{chain.start_predicts}, expected {expected}")  # fmt: skip


def check_parts(settings: FinalTestSettings) -> None:
    """No part of a T week runs before the rehearsal of the evaluation has passed.

    Raises:
        ValueError: If a part that is not a rehearsal part does not wait for r-eval.
    """
    for part in settings.parts.values():
        if part.is_rehearsal:
            continue
        if not settings.depends_on(part.name, REHEARSAL_GATE_PART):
            raise ValueError(f"part {part.name} does not wait for {REHEARSAL_GATE_PART}")
    if tuple(settings.orders) != ORDERS:
        raise ValueError(f"the orders {settings.orders} are not {ORDERS}")


def check_final_test_settings(
    settings: FinalTestSettings, manifest: FoldManifest, project_root: Path
) -> None:
    """Every check of the module docstring, and the sha256 of the locks and sources."""
    check_committed(project_root, settings.locks)
    check_committed(project_root, settings.sources)
    check_weeks(settings, manifest)
    check_windows(settings, manifest)
    check_chains(settings, manifest)
    check_parts(settings)
    if settings.lightgbm_read_trees > settings.lightgbm_train_trees:
        raise ValueError("the LightGBM arm is read at more trees than it is trained")


def load_final_test_settings(
    path: Path, manifest: FoldManifest, project_root: Path
) -> FinalTestSettings:
    """Read and check configs/v2/final_test.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = parse_settings(raw)
    check_final_test_settings(settings, manifest, project_root)
    return settings
