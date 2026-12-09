"""The settings of v2-s4-m3: the arms side by side and the ranker's lock (docs/proposal.md §5.13).

configs/v2/ranking_final.yaml, committed before m3's first job and never extended after a result.
Its runs build on three committed configs, each checked by its sha256 here: m1's search
(configs/v2/ranking_search.yaml: S2-f1), phase B of DCNv2 (configs/v2/ranking_dcnv2_search.yaml:
C) and the blend's form (configs/v2/ranking.yaml).

This module imports neither polars, torch nor lightgbm.
"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.config import SelectionRule
from hmrec.ranking.dcn_search_settings import DcnConfig

LIGHTGBM_PARTS_ROLE = ("diagnostic", "seed_spread")
ARMS, LOCK_LGB, LOCK_DCN, LOCK_BLEND = "arms", "lock-lgb", "lock-dcn", "lock-blend"
CATT_UNIT = "catt-unit"
SOURCE_NAMES = ("lightgbm", "dcnv2", "blend")


@dataclass(frozen=True)
class Source:
    """A committed config m3 builds on: its path, its sha256 and the run it names."""

    config: str
    sha256: str
    run: str


@dataclass(frozen=True)
class LgbRun:
    """One LightGBM run: S2-f1's settings with these values (m1's code)."""

    name: str
    groups: tuple[str, ...]
    seed: int
    max_trees: int
    read_every: int
    role: str


@dataclass(frozen=True)
class DcnRunChange:
    """One DCNv2 run: C's settings with the item ID and, perhaps, the attention (phase B's code)."""

    name: str
    item_id: bool
    attention: bool


@dataclass(frozen=True)
class FinalPart:
    """One part: one job.

    Attributes:
        name: The part's name.
        machine: The machine type the job must run on.
        device: "cuda" or "cpu".
        targets: The V weeks of the part.
        runs: The runs it trains (LightGBM or DCNv2), none for arms and the lock's parts.
        seeds: A DCNv2 part's seeds.
    """

    name: str
    machine: str
    device: str
    targets: tuple[str, ...]
    runs: tuple[str, ...]
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class LockSettings:
    """The lock: its file, the two arms it serves, the check's tolerances."""

    file: str
    lightgbm_run: str
    lightgbm_trees: int
    lightgbm_seed: int
    dcnv2_run: str
    dcnv2_seed: int
    dcn_sum_tolerance: float


@dataclass(frozen=True)
class FinalSettings:
    """configs/v2/ranking_final.yaml."""

    milestone: str
    state: str
    ranking_state: str
    lgb_state: str
    dcn_state: str
    sources: dict[str, Source]
    lightgbm_runs: dict[str, LgbRun]
    dcnv2_base: DcnConfig
    dcnv2_runs: dict[str, DcnRunChange]
    seeds: tuple[int, ...]
    min_relative_improvement: float
    min_folds_better: int
    lock: LockSettings
    parts: dict[str, FinalPart]
    labels_purpose: str
    parallel_cpu_jobs: int
    parallel_gpu_jobs: int
    cap_usd: float

    def part(self, name: str) -> FinalPart:
        """The named part.

        Raises:
            ValueError: If the config names no such part.
        """
        if name not in self.parts:
            raise ValueError(f"configs/v2/ranking_final.yaml names no part {name!r}")
        return self.parts[name]

    def dcn_config(self, name: str) -> DcnConfig:
        """A DCNv2 run's configuration: C's with its item ID and attention."""
        change = self.dcnv2_runs[name]
        return self.dcnv2_base.with_change({"item_id": change.item_id,
                                            "attention": change.attention})  # fmt: skip

    def parts_of(self, kind: str) -> list[str]:
        """The parts of a kind ("lightgbm", "dcnv2", or a part's name), in the config's order."""
        if kind == "lightgbm":
            return [name for name, part in self.parts.items()
                    if part.runs and part.runs[0] in self.lightgbm_runs]  # fmt: skip
        if kind == "dcnv2":
            return [name for name, part in self.parts.items()
                    if part.runs and part.runs[0] in self.dcnv2_runs]  # fmt: skip
        return [kind] if kind in self.parts else []


def file_sha256(path: Path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sources(raw: Mapping[str, Any], project_root: Path) -> dict[str, Source]:
    """The three sources, each checked by its sha256.

    Raises:
        ValueError: If a source is missing or its file does not have the recorded sha256.
    """
    sources = {}
    for name in SOURCE_NAMES:
        entry = raw[name]
        source = Source(str(entry["config"]), str(entry["sha256"]), str(entry.get("run", "")))
        if file_sha256(project_root / source.config) != source.sha256:
            raise ValueError(f"{source.config} does not have the sha256 m3 records")
        sources[name] = source
    return sources


def load_part(name: str, raw: Mapping[str, Any], seeds: tuple[int, ...]) -> FinalPart:
    """One part (a DCNv2 part's seeds default to the config's).

    Raises:
        ValueError: If its device is not cuda or cpu.
    """
    device = str(raw["device"])
    if device not in ("cuda", "cpu"):
        raise ValueError(f"part {name}: device {device!r} is not cuda or cpu")
    runs = tuple(str(item) for item in raw.get("runs", ()))
    part_seeds = tuple(int(seed) for seed in raw.get("seeds", seeds)) if runs else ()
    return FinalPart(name, str(raw["machine"]), device,
                     tuple(str(week) for week in raw["targets"]), runs, part_seeds)  # fmt: skip


def check_final_settings(settings: FinalSettings, selection: SelectionRule) -> None:
    """The rules of the config that the code relies on.

    Raises:
        ValueError: If the rule differs from configs/selection_rule.yaml, a run's role or
            trees are not valid, a part mixes LightGBM and DCNv2 runs or names an unknown run, or
            a run is in no part.
    """
    if (settings.min_relative_improvement, settings.min_folds_better) != (
        selection.min_relative_improvement,
        selection.min_folds_better,
    ):
        raise ValueError("the blend's rule differs from configs/selection_rule.yaml")
    for run in settings.lightgbm_runs.values():
        if run.role not in LIGHTGBM_PARTS_ROLE or run.max_trees % run.read_every:
            raise ValueError(f"{run.name}: role {run.role} or trees {run.max_trees} not valid")
    named: set[str] = set()
    for part in settings.parts.values():
        known = [run in settings.lightgbm_runs for run in part.runs]
        if any(run not in settings.lightgbm_runs and run not in settings.dcnv2_runs
               for run in part.runs) or (known and len(set(known)) > 1):  # fmt: skip
            raise ValueError(f"part {part.name}: unknown runs, or LightGBM and DCNv2 runs mixed")
        named |= set(part.runs)
    every = set(settings.lightgbm_runs) | set(settings.dcnv2_runs)
    if named != every:
        raise ValueError(f"runs in no part: {sorted(every - named)}")


def load_final_settings(path: Path, project_root: Path, selection: SelectionRule) -> FinalSettings:
    """configs/v2/ranking_final.yaml as FinalSettings (see check_final_settings)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    seeds = tuple(int(seed) for seed in raw["seeds"])
    base, lock = raw["dcnv2_base"], raw["lock"]
    settings = FinalSettings(
        milestone=str(raw["milestone"]), state=str(raw["state"]),
        ranking_state=str(raw["ranking_state"]), lgb_state=str(raw["lgb_state"]),
        dcn_state=str(raw["dcn_state"]), sources=load_sources(raw["sources"], project_root),
        lightgbm_runs={str(name): LgbRun(str(name), tuple(str(g) for g in run["groups"]),
                                         int(run["seed"]), int(run["max_trees"]),
                                         int(run["read_every"]), str(run["role"]))
                       for name, run in raw["lightgbm_runs"].items()},
        dcnv2_base=DcnConfig(int(base["epochs"]), float(base["learning_rate"]),
                             int(base["cross_layers"]), False, False),
        dcnv2_runs={str(name): DcnRunChange(str(name), bool(run["item_id"]),
                                            bool(run["attention"]))
                    for name, run in raw["dcnv2_runs"].items()},
        seeds=seeds,
        min_relative_improvement=float(raw["blend_rule"]["min_relative_improvement"]),
        min_folds_better=int(raw["blend_rule"]["min_folds_better"]),
        lock=LockSettings(
            file=str(lock["file"]), lightgbm_run=str(lock["serve_lightgbm"]["run"]),
            lightgbm_trees=int(lock["serve_lightgbm"]["trees"]),
            lightgbm_seed=int(lock["serve_lightgbm"]["seed"]),
            dcnv2_run=str(lock["serve_dcnv2"]["run"]), dcnv2_seed=int(lock["serve_dcnv2"]["seed"]),
            dcn_sum_tolerance=float(lock["dcn_sum_tolerance"]),
        ),
        parts={str(name): load_part(str(name), part, seeds)
               for name, part in raw["parts"].items()},
        labels_purpose=str(raw["labels_purpose"]),
        parallel_cpu_jobs=int(raw["parallel_cpu_jobs"]),
        parallel_gpu_jobs=int(raw["parallel_gpu_jobs"]), cap_usd=float(raw["cap_usd"]),
    )  # fmt: skip
    check_final_settings(settings, selection)
    return settings
