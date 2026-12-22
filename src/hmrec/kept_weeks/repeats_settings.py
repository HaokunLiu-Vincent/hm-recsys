"""The settings of R12's repeats on V4 (v2-s6-m3, part C3; configs/v2/r12_repeats.yaml).

The loader checks what the measurement rests on: V4 is a V week and the update's week is the one
before it; one variant uses the kept checkpoint; two variants are deterministic; every part's
variants exist; and every part after the control waits, through its `after` chain, for the control's
check.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.data.folds import FoldManifest
from hmrec.frozen_candidates.steps import predicted_week

NO_UPDATE, AS_TODAY, DETERMINISTIC = "none", "as_today", "deterministic"
UPDATES = (NO_UPDATE, AS_TODAY, DETERMINISTIC)
CONTROL_CHECK = "control-check"
CPU, CUDA = "cpu", "cuda"


@dataclass(frozen=True)
class Variant:
    """One checkpoint of R12 for V4.

    Attributes:
        name: Its name ("kept", "today1", "det1").
        update: "none" (the kept checkpoint), "as_today" or "deterministic".
        has_week: False if only its checkpoint is made (no table, no lists).
    """

    name: str
    update: str
    has_week: bool


@dataclass(frozen=True)
class RepeatPart:
    """One part: one job on one device, over some variants, after other parts."""

    name: str
    device: str
    variants: tuple[str, ...]
    after: tuple[str, ...]


@dataclass(frozen=True)
class Record:
    """Where V4's record lies: the folders in its state, and its values in the repository."""

    state: str
    copied: tuple[str, ...]
    prerank_model: str
    lightgbm_model: str
    dcnv2_model: str
    values: str


@dataclass(frozen=True)
class DecisionRule:
    """Decision 4 of the user's task of 2026-12-22 (see the config)."""

    order: str
    max_time_ratio: float
    max_relative_loss: float


@dataclass(frozen=True)
class RepeatSettings:
    """configs/v2/r12_repeats.yaml (see the file for every field)."""

    milestone: str
    state: str
    week: str
    update_week: str
    start: str
    kept_checkpoint: str
    variants: Mapping[str, Variant]
    record: Record
    machines: Mapping[str, str]
    parts: Mapping[str, RepeatPart]
    float_relative: float
    sum_relative: float
    decision: DecisionRule
    seed_noise: float

    def variant_state(self, name: str) -> str:
        """A variant's own state root, below the bucket."""
        return f"{self.state}-{self.variants[name].name}"

    def part(self, name: str) -> RepeatPart:
        """A part of the config.

        Raises:
            ValueError: If the config names no such part.
        """
        if name not in self.parts:
            raise ValueError(f"the parts are {list(self.parts)}, not {name!r}")
        return self.parts[name]

    def updated(self, update: str) -> tuple[str, ...]:
        """The variants made by one kind of update, in the config's order."""
        return tuple(name for name, variant in self.variants.items() if variant.update == update)

    @property
    def control(self) -> str:
        """The variant with the kept checkpoint."""
        return self.updated(NO_UPDATE)[0]

    def waits_for(self, name: str) -> set[str]:
        """Every part a part waits for, through its `after` chain."""
        waiting: set[str] = set()
        ahead = list(self.part(name).after)
        while ahead:
            part = ahead.pop()
            if part not in waiting:
                waiting.add(part)
                ahead += self.part(part).after
        return waiting


def check_settings(settings: RepeatSettings, manifest: FoldManifest) -> None:
    """The rules of the module docstring.

    Raises:
        ValueError: If one is broken.
    """
    if manifest.get(settings.week).phase != "V":
        raise ValueError(f"the repeats are measured on a V week, not on {settings.week}")
    if predicted_week(manifest, settings.update_week) != settings.week:
        raise ValueError(f"an update on {settings.update_week} does not predict {settings.week}")
    counts = {update: len(settings.updated(update)) for update in UPDATES}
    if counts[NO_UPDATE] != 1 or counts[DETERMINISTIC] != 2 or counts[AS_TODAY] < 2:
        raise ValueError(f"one control, two deterministic and some repeats as today: {counts}")
    if not settings.variants[settings.updated(DETERMINISTIC)[0]].has_week:
        raise ValueError("the first deterministic update needs its week (decision 4)")
    for part in settings.parts.values():
        unknown = [name for name in part.variants if name not in settings.variants]
        if unknown or part.device not in settings.machines:
            raise ValueError(f"{part.name}: unknown variants {unknown} or device {part.device!r}")
        others = [name for name in part.variants if name != settings.control]
        if others and CONTROL_CHECK not in settings.waits_for(part.name):
            raise ValueError(f"{part.name} does not wait for {CONTROL_CHECK}")


def parse_variants(section: Mapping[str, Mapping[str, Any]]) -> dict[str, Variant]:
    """The variants of the config.

    Raises:
        ValueError: If a variant names another kind of update.
    """
    variants = {}
    for name, fields in section.items():
        update = str(fields["update"])
        if update not in UPDATES:
            raise ValueError(f"{name}: the updates are {UPDATES}, not {update!r}")
        variants[str(name)] = Variant(str(name), update, bool(fields["week"]))
    return variants


def load_repeat_settings(config_file: Path, manifest: FoldManifest) -> RepeatSettings:
    """Read and check configs/v2/r12_repeats.yaml.

    Raises:
        ValueError: If a rule of the module docstring is broken.
    """
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    record, decision = raw["record"], raw["decision"]
    parts = {
        str(name): RepeatPart(str(name), str(fields["device"]), tuple(fields["variants"]),
                              tuple(fields["after"]))
        for name, fields in raw["parts"].items()
    }  # fmt: skip
    settings = RepeatSettings(
        milestone=str(raw["milestone"]),
        state=str(raw["state"]),
        week=str(raw["week"]),
        update_week=str(raw["update_week"]),
        start=str(raw["start"]),
        kept_checkpoint=str(raw["kept_checkpoint"]),
        variants=parse_variants(raw["variants"]),
        record=Record(
            str(record["state"]),
            tuple(record["copied"]),
            str(record["prerank_model"]),
            str(record["lightgbm_model"]),
            str(record["dcnv2_model"]),
            str(record["values"]),
        ),
        machines={str(device): str(machine) for device, machine in raw["machines"].items()},
        parts=parts,
        float_relative=float(raw["control"]["float_relative"]),
        sum_relative=float(raw["control"]["sum_relative"]),
        decision=DecisionRule(
            str(decision["order"]),
            float(decision["max_time_ratio"]),
            float(decision["max_relative_loss"]),
        ),
        seed_noise=float(raw["seed_noise"]),
    )
    check_settings(settings, manifest)
    return settings
