"""The settings of phase B of DCNv2, its search (v2-s4-m2; docs/proposal.md §5.12).

configs/v2/ranking_dcnv2_search.yaml, committed before phase B's first job and never extended
after a result. Everything a candidate does not change is phase A's (configs/v2/ranking_dcnv2.yaml,
checked by its sha256 here). A training's configuration is a DcnConfig: the five values phase B
can change (the epochs, the learning rate, the cross layers, the item ID, the attention); a
candidate's configuration is the configuration of the incumbent it is compared with, with its
change (hmrec.ranking.dcn_search_plan resolves it from the records).

This module imports neither polars, torch nor lightgbm.
"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from hmrec.config import SelectionRule
from hmrec.ranking.dcn_settings import DcnSettings, as_tuple, load_dcn_settings

STAGES = ("B1", "B2", "A1", "A2", "A3", "C")
RULE_D4 = "rule_d4"
BLENDS = "blends"
ATTENTION_FORM = "scaled_dot_product"
# The values a candidate may change, with their types.
CHANGES = {"epochs": int, "learning_rate": float, "cross_layers": int, "item_id": bool,
           "attention": bool}  # fmt: skip


@dataclass(frozen=True)
class DcnConfig:
    """The five values of a training that phase B can change (the rest is phase A's).

    Attributes:
        epochs: The epochs of the training (its cosine spans them).
        learning_rate: AdamW's rate at the first epoch.
        cross_layers: The cross layers (0: the deep branch alone, A1).
        item_id: True if the candidate's article gets its ID embedding (A2, A3).
        attention: True if the attention over the last purchases is added (A3; needs the ID).
    """

    epochs: int
    learning_rate: float
    cross_layers: int
    item_id: bool
    attention: bool

    def with_change(self, change: Mapping[str, Any]) -> "DcnConfig":
        """This configuration with a candidate's change.

        Raises:
            ValueError: If the change names a value phase B cannot change, or adds the attention
                without the ID.
        """
        unknown = sorted(set(change) - set(CHANGES))
        if unknown:
            raise ValueError(f"a change of {unknown}: phase B changes only {sorted(CHANGES)}")
        values = {name: CHANGES[name](value) for name, value in change.items()}
        config = replace(self, **values)
        if config.attention and not config.item_id:
            raise ValueError("the attention reads the item ID's table: it needs item_id")
        return config

    def changes_from(self, other: "DcnConfig") -> dict[str, Any]:
        """The values of this configuration that differ from the other's."""
        mine, theirs = self.as_dict(), other.as_dict()
        return {name: value for name, value in mine.items() if theirs[name] != value}

    def as_dict(self) -> dict[str, Any]:
        """The five values by name (for records)."""
        return {"epochs": self.epochs, "learning_rate": self.learning_rate,
                "cross_layers": self.cross_layers, "item_id": self.item_id,
                "attention": self.attention}  # fmt: skip


@dataclass(frozen=True)
class ItemIdSettings:
    """The item ID embedding (A2, A3).

    Attributes:
        width: d, the width of a row of the table.
        min_rows: An article needs this many training rows for a row of its own.
        unknown_row: The shared row of every other article.
        padding_row: The row of an empty slot of a history (zero, never trained).
        dropout: The probability that a training row's candidate ID is replaced by the unknown
            row, drawn anew every epoch (never when scoring, never a history's IDs).
        dropout_stream: The dropout's generator is default_rng([seed, dropout_stream]).
    """

    width: int
    min_rows: int
    unknown_row: int
    padding_row: int
    dropout: float
    dropout_stream: int


@dataclass(frozen=True)
class SearchRuleSettings:
    """The rule's numbers: configs/selection_rule.yaml's two, and phase B's two bands."""

    min_relative_improvement: float
    min_folds_better: int
    about_equal: float
    fewer_epochs_within: float


@dataclass(frozen=True)
class Candidate:
    """One candidate: its stage and its change (None for C: rule D4 resolves it)."""

    name: str
    stage: str
    change: dict[str, Any] | None


@dataclass(frozen=True)
class SearchPart:
    """One part: one job.

    Attributes:
        name: The part's name (b1-V1, ..., blends).
        machine: The machine type the job must run on.
        device: "cuda" or "cpu".
        targets: The V weeks of the part.
        candidates: The candidates it trains, in order (none for blends).
        seeds: The seeds it trains of each candidate.
    """

    name: str
    machine: str
    device: str
    targets: tuple[str, ...]
    candidates: tuple[str, ...]
    seeds: tuple[int, ...]

    @property
    def trains(self) -> bool:
        """True for a part that trains (every part but blends)."""
        return bool(self.candidates)


@dataclass(frozen=True)
class DcnSearchSettings:
    """configs/v2/ranking_dcnv2_search.yaml, with phase A's settings it builds on."""

    milestone: str
    phase_a: DcnSettings
    state: str
    incumbent_runs: tuple[str, ...]
    incumbent_epochs: int
    rule: SearchRuleSettings
    item_id: ItemIdSettings
    history_length: int
    attention_form: str
    candidates: dict[str, Candidate]
    seeds: tuple[int, ...]
    parts: dict[str, SearchPart]
    labels_purpose: str
    parallel_gpu_jobs: int
    cap_usd: float

    def part(self, name: str) -> SearchPart:
        """The named part.

        Raises:
            ValueError: If the config names no such part.
        """
        if name not in self.parts:
            raise ValueError(f"configs/v2/ranking_dcnv2_search.yaml names no part {name!r}")
        return self.parts[name]

    def base_config(self) -> DcnConfig:
        """Phase A's reference: the first incumbent's configuration."""
        model, training = self.phase_a.model, self.phase_a.training
        return DcnConfig(epochs=self.incumbent_epochs, learning_rate=training.learning_rate,
                         cross_layers=model.cross_layers, item_id=False,
                         attention=False)  # fmt: skip

    def of_stage(self, stage: str) -> list[Candidate]:
        """The stage's candidates, in the config's order."""
        return [candidate for candidate in self.candidates.values() if candidate.stage == stage]

    def parts_of(self, prefix: str) -> list[SearchPart]:
        """The parts whose name starts with the prefix, in the config's order."""
        return [part for name, part in self.parts.items() if name.startswith(prefix)]


def file_sha256(path: Path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_candidate(name: str, raw: Mapping[str, Any]) -> Candidate:
    """One candidate of the config.

    Raises:
        ValueError: If its stage is unknown, or its change is neither a mapping nor rule_d4.
    """
    stage = str(raw["stage"])
    if stage not in STAGES:
        raise ValueError(f"candidate {name}: stage {stage!r} is not one of {STAGES}")
    change = raw["change"]
    if change == RULE_D4:
        return Candidate(name, stage, None)
    if not isinstance(change, Mapping):
        raise ValueError(f"candidate {name}: its change is a mapping or {RULE_D4!r}")
    return Candidate(name, stage, dict(change))


def load_part(name: str, raw: Mapping[str, Any], seeds: tuple[int, ...]) -> SearchPart:
    """One part of the config (its seeds default to the config's).

    Raises:
        ValueError: If its device is not cuda or cpu.
    """
    device = str(raw["device"])
    if device not in ("cuda", "cpu"):
        raise ValueError(f"part {name}: device {device!r} is not cuda or cpu")
    part_seeds = tuple(int(seed) for seed in raw.get("seeds", seeds))
    candidates = tuple(str(item) for item in as_tuple(raw.get("candidates")))
    return SearchPart(name, str(raw["machine"]), device,
                      tuple(str(week) for week in raw["targets"]), candidates,
                      part_seeds if candidates else ())  # fmt: skip


def check_search_settings(settings: DcnSearchSettings, selection: SelectionRule) -> None:
    """The rules of the config that the code relies on.

    Raises:
        ValueError: If the state is not phase A's, the rule differs from
            configs/selection_rule.yaml, the item ID's rows or the attention's form are not the
            ones the code builds, a part names an unknown candidate or a target without a
            window, a candidate's change is not valid on the base, or a stage has no candidate.
    """
    if settings.state != settings.phase_a.state:
        raise ValueError(f"phase B writes into m2's state {settings.phase_a.state}, not "
                         f"{settings.state}")  # fmt: skip
    rule = settings.rule
    if (rule.min_relative_improvement, rule.min_folds_better) != (
        selection.min_relative_improvement,
        selection.min_folds_better,
    ):
        raise ValueError("the rule's numbers differ from configs/selection_rule.yaml")
    item = settings.item_id
    if (item.padding_row, item.unknown_row) != (0, 1) or not 0 <= item.dropout < 1:
        raise ValueError("the item ID's padding row is 0, its unknown row 1, its dropout in [0, 1)")
    if settings.attention_form != ATTENTION_FORM:
        raise ValueError(f"the attention's form is {ATTENTION_FORM}, not {settings.attention_form}")
    base = settings.base_config()
    for candidate in settings.candidates.values():
        if candidate.change is not None:
            base.with_change(candidate.change)
    for stage in STAGES:
        if not settings.of_stage(stage):
            raise ValueError(f"stage {stage} has no candidate")
    for part in settings.parts.values():
        unknown = [name for name in part.candidates if name not in settings.candidates]
        if unknown:
            raise ValueError(f"part {part.name} names unknown candidates {unknown}")
        missing = [week for week in part.targets if week not in settings.phase_a.targets]
        if missing:
            raise ValueError(f"part {part.name}: targets {missing} have no training window")


def load_dcn_search_settings(
    path: Path, project_root: Path, selection: SelectionRule
) -> DcnSearchSettings:
    """configs/v2/ranking_dcnv2_search.yaml as DcnSearchSettings (see check_search_settings).

    Args:
        path: The config.
        project_root: The repository's root (phase A's config path is relative to it).
        selection: configs/selection_rule.yaml.

    Raises:
        ValueError: If phase A's config does not have the recorded sha256.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    phase_a_file = project_root / str(raw["phase_a"]["config"])
    if file_sha256(phase_a_file) != str(raw["phase_a"]["sha256"]):
        raise ValueError(f"{raw['phase_a']['config']} does not have the sha256 phase B records")
    seeds = tuple(int(seed) for seed in raw["seeds"])
    item, rule, incumbent = raw["item_id"], raw["rule"], raw["incumbent"]
    settings = DcnSearchSettings(
        milestone=str(raw["milestone"]), phase_a=load_dcn_settings(phase_a_file),
        state=str(raw["state"]), incumbent_runs=as_tuple(incumbent["runs"]),
        incumbent_epochs=int(incumbent["epochs"]),
        rule=SearchRuleSettings(
            min_relative_improvement=float(rule["min_relative_improvement"]),
            min_folds_better=int(rule["min_folds_better"]),
            about_equal=float(rule["about_equal"]),
            fewer_epochs_within=float(rule["fewer_epochs_within"]),
        ),
        item_id=ItemIdSettings(
            width=int(item["width"]), min_rows=int(item["min_rows"]),
            unknown_row=int(item["unknown_row"]), padding_row=int(item["padding_row"]),
            dropout=float(item["dropout"]), dropout_stream=int(item["dropout_stream"]),
        ),
        history_length=int(raw["history"]["length"]),
        attention_form=str(raw["attention"]["form"]),
        candidates={str(name): load_candidate(str(name), value)
                    for name, value in raw["candidates"].items()},
        seeds=seeds,
        parts={str(name): load_part(str(name), part, seeds)
               for name, part in raw["parts"].items()},
        labels_purpose=str(raw["labels_purpose"]),
        parallel_gpu_jobs=int(raw["parallel_gpu_jobs"]), cap_usd=float(raw["cap_usd"]),
    )  # fmt: skip
    check_search_settings(settings, selection)
    return settings
