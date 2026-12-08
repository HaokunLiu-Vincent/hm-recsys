"""The settings of phase A of DCNv2 (v2-s4-m2; docs/proposal.md §5.12).

configs/v2/ranking_dcnv2.yaml, committed before m2's first job and never extended after a
result. Every part a job may run is named there (`parts`); hmrec.ranking.dcn_plan says which
one is runnable.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

UNIT_GPU, UNIT_CPU, LGB600, GATE = "unit-gpu", "unit-cpu", "lgb600", "gate"
REF_PREFIX = "ref-"
SHUFFLED = "shuffled"
COSINE_PER_EPOCH = "cosine_per_epoch"
KEEP_VALUES = ("model", "models", "last_scores", "scores")


@dataclass(frozen=True)
class DcnInputs:
    """The model's inputs (the LightGBM arm's): columns, training rows, the transform.

    Attributes:
        groups: The wide table's groups read (f0, f1), in the table's order.
        negatives: m0's samples at this many negatives per positive.
        categorical: The article codes, each embedded; every other column is numeric.
        embedding_dim: The width of each code's embedding.
        clip: The z-scores are clipped to [-clip, clip].
        read_block_rows: Rows per block of the moments and the transform (memory only).
    """

    groups: tuple[str, ...]
    negatives: int
    categorical: tuple[str, ...]
    embedding_dim: int
    clip: float
    read_block_rows: int


@dataclass(frozen=True)
class DcnModel:
    """The reference's DCNv2: low-rank cross layers and a parallel deep branch."""

    cross_layers: int
    cross_rank: int
    deep_dims: tuple[int, ...]
    dropout: float


@dataclass(frozen=True)
class DcnTraining:
    """The training: AdamW with a cosine stepped per epoch, whole-query batches, the seeds."""

    data_order: str
    batch_rows: int
    epochs: int
    learning_rate: float
    weight_decay: float
    schedule: str
    listwise_weight: float
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class DcnMeasure:
    """MAP@k, the rows per scoring pass, and the pre-ranker check's tolerance."""

    k: int
    score_batch_rows: int
    prerank_check_tolerance: float


@dataclass(frozen=True)
class LightgbmArm:
    """The LightGBM arm read again: m1's run, at `trees` (the rule read it at rule_trees)."""

    run: str
    trees: int
    rule_trees: int


@dataclass(frozen=True)
class DcnPart:
    """One part: one job.

    Attributes:
        name: The part's name (unit-gpu, unit-cpu, lgb600, ref-V1 ... ref-V4, gate).
        machine: The machine type the job must run on.
        device: "cuda" or "cpu": the job's device.
        targets: The V weeks of the part.
        seeds: The trainings' seeds (DCNv2 parts only).
        epochs: The epochs trained (unit-cpu: 1 of the schedule's `training.epochs`).
        score_parts: Score only this many wide parts of the target (None: all of them).
        keep: What the part keeps (model or models, last_scores, scores).
    """

    name: str
    machine: str
    device: str
    targets: tuple[str, ...]
    seeds: tuple[int, ...]
    epochs: int
    score_parts: int | None
    keep: tuple[str, ...]

    @property
    def trains(self) -> bool:
        """True for a DCNv2 part (it trains models)."""
        return bool(self.seeds)

    @property
    def measured(self) -> bool:
        """True if the part reads labels: every part but unit-cpu."""
        return self.name != UNIT_CPU


@dataclass(frozen=True)
class DcnSettings:
    """configs/v2/ranking_dcnv2.yaml."""

    milestone: str
    state: str
    ranking_state: str
    lgb_state: str
    targets: dict[str, tuple[str, ...]]
    inputs: DcnInputs
    model: DcnModel
    training: DcnTraining
    measure: DcnMeasure
    lightgbm_arm: LightgbmArm
    parts: dict[str, DcnPart]
    labels_purpose: str
    parallel_gpu_jobs: int
    cap_usd: float

    def part(self, name: str) -> DcnPart:
        """The named part.

        Raises:
            ValueError: If the config names no such part.
        """
        if name not in self.parts:
            raise ValueError(f"configs/v2/ranking_dcnv2.yaml names no part {name!r}")
        return self.parts[name]

    def ref_parts(self) -> list[DcnPart]:
        """ref-V1 ... ref-V4, in the config's order."""
        return [part for name, part in self.parts.items() if name.startswith(REF_PREFIX)]


def as_tuple(value: Any) -> tuple[Any, ...]:
    """A YAML list as a tuple (an absent value: empty)."""
    return tuple(value or ())


def load_part(name: str, raw: Mapping[str, Any]) -> DcnPart:
    """One part of the config.

    Raises:
        ValueError: If its device is not cuda or cpu, or it keeps an unknown output.
    """
    device = str(raw["device"])
    if device not in ("cuda", "cpu"):
        raise ValueError(f"part {name}: device {device!r} is not cuda or cpu")
    keep = tuple(str(item) for item in as_tuple(raw.get("keep")))
    if any(item not in KEEP_VALUES for item in keep):
        raise ValueError(f"part {name}: keep {keep} names an output outside {KEEP_VALUES}")
    seeds = tuple(int(seed) for seed in as_tuple(raw.get("seeds")))
    score_parts = raw.get("score_parts")
    return DcnPart(
        name=name, machine=str(raw["machine"]), device=device,
        targets=tuple(str(week) for week in raw["targets"]), seeds=seeds,
        epochs=int(raw.get("epochs", 0)),
        score_parts=None if score_parts is None else int(score_parts), keep=keep,
    )  # fmt: skip


def check_settings(settings: DcnSettings) -> None:
    """The rules of the config that the code relies on.

    Raises:
        ValueError: If the data order or the schedule is not the reference's, a part's target
            has no window, a training part trains more epochs than the schedule's, or the LightGBM
            arm's trees are not positive.
    """
    training = settings.training
    if training.data_order != SHUFFLED or training.schedule != COSINE_PER_EPOCH:
        raise ValueError("phase A trains with the shuffled order and the cosine per epoch")
    if not 0 <= training.listwise_weight <= 1 or training.epochs <= 0:
        raise ValueError("the listwise weight must be in [0, 1] and the epochs positive")
    for part in settings.parts.values():
        missing = [week for week in part.targets if week not in settings.targets]
        if missing:
            raise ValueError(f"part {part.name}: targets {missing} have no training window")
        if part.trains and not 0 < part.epochs <= training.epochs:
            raise ValueError(f"part {part.name}: {part.epochs} epochs, the schedule has "
                             f"{training.epochs}")  # fmt: skip
    if settings.lightgbm_arm.trees <= 0:
        raise ValueError("the LightGBM arm's trees must be positive")


def load_dcn_settings(path: Path) -> DcnSettings:
    """configs/v2/ranking_dcnv2.yaml as DcnSettings (see check_settings)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    inputs, model, training = raw["inputs"], raw["model"], raw["training"]
    measure, arm = raw["measure"], raw["lightgbm_arm"]
    settings = DcnSettings(
        milestone=str(raw["milestone"]), state=str(raw["state"]),
        ranking_state=str(raw["ranking_state"]), lgb_state=str(raw["lgb_state"]),
        targets={str(week): as_tuple(weeks) for week, weeks in raw["targets"].items()},
        inputs=DcnInputs(
            groups=as_tuple(inputs["groups"]), negatives=int(inputs["negatives"]),
            categorical=as_tuple(inputs["categorical"]),
            embedding_dim=int(inputs["embedding_dim"]), clip=float(inputs["clip"]),
            read_block_rows=int(inputs["read_block_rows"]),
        ),
        model=DcnModel(
            cross_layers=int(model["cross_layers"]), cross_rank=int(model["cross_rank"]),
            deep_dims=tuple(int(width) for width in model["deep_dims"]),
            dropout=float(model["dropout"]),
        ),
        training=DcnTraining(
            data_order=str(training["data_order"]), batch_rows=int(training["batch_rows"]),
            epochs=int(training["epochs"]), learning_rate=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]), schedule=str(training["schedule"]),
            listwise_weight=float(training["listwise_weight"]),
            seeds=tuple(int(seed) for seed in training["seeds"]),
        ),
        measure=DcnMeasure(
            k=int(measure["k"]), score_batch_rows=int(measure["score_batch_rows"]),
            prerank_check_tolerance=float(measure["prerank_check_tolerance"]),
        ),
        lightgbm_arm=LightgbmArm(run=str(arm["run"]), trees=int(arm["trees"]),
                                 rule_trees=int(arm["rule_trees"])),
        parts={str(name): load_part(str(name), part) for name, part in raw["parts"].items()},
        labels_purpose=str(raw["labels_purpose"]),
        parallel_gpu_jobs=int(raw["parallel_gpu_jobs"]), cap_usd=float(raw["cap_usd"]),
    )  # fmt: skip
    check_settings(settings)
    return settings
