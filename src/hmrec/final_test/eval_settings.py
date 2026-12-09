"""The settings of the evaluation of stage 5 (docs/proposal.md §5.14; configs/v2/final_eval.yaml).

The evaluation is written and rehearsed on V4 in v2-s5-m0 and run once on T1-T4 in v2-s5-m1, at
m0's commit with no new code. Its config fixes, before any prediction of a T week exists, what
is measured, the advisor's predictions, the descriptions of the result and the Kaggle choice;
the evaluation applies them to its numbers by this config, not by judgement.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ORDERS = ("blend", "lightgbm", "v1", "dcnv2", "prerank", "rrf", "upper_bound")
STAGES = ("union_recall_800", "panel_recall_300", "retention")
SLICES = ("all", "no_history", "new_article")
INSIDE, BELOW, ABOVE = "inside", "below", "above"


@dataclass(frozen=True)
class EvalRun:
    """One run of the evaluation: the rehearsal (m0) or the T evaluation (m1)."""

    milestone: str
    weeks: tuple[str, ...]
    state: str


@dataclass(frozen=True)
class Prediction:
    """A range of the relative difference first / second - 1 of the pooled MAP@12."""

    name: str
    first: str
    second: str
    low: float
    high: float

    def verdict(self, difference: float) -> str:
        """The verdict: inside, below or above the range (the bounds are inside)."""
        if difference < self.low:
            return BELOW
        if difference > self.high:
            return ABOVE
        return INSIDE


@dataclass(frozen=True)
class Description:
    """A description of the result, true or false by rule.

    It holds if first is at least `margin` above second (relative, pooled) and higher in at
    least `weeks` of the weeks.
    """

    name: str
    first: str
    second: str
    margin: float
    weeks: int

    def holds(self, difference: float, weeks_higher: int) -> bool:
        """Whether the description holds for these numbers."""
        return difference >= self.margin and weeks_higher >= self.weeks


@dataclass(frozen=True)
class GateSettings:
    """What the gate checks and where it records (configs/v2/final_eval.yaml, gate)."""

    fingerprint_entries: tuple[str, ...]
    rehearsal_table: str
    access_table: str
    result_table: str
    purpose: str


@dataclass(frozen=True)
class EvalSettings:
    """configs/v2/final_eval.yaml."""

    rehearsal: EvalRun
    t: EvalRun
    predictions_state: str
    v1_state: str
    k: int
    slices: tuple[str, ...]
    orders: tuple[str, ...]
    stages: tuple[str, ...]
    predictions: tuple[Prediction, ...]
    predictions_author: str
    descriptions: tuple[Description, ...]
    kaggle_first_choice: str
    kaggle_otherwise: str
    exact_within: float
    gpu_within: float
    gpu_orders: tuple[str, ...]
    gate: GateSettings


def read_run(raw: Mapping[str, Any]) -> EvalRun:
    """One run of the evaluation."""
    return EvalRun(str(raw["milestone"]), tuple(str(w) for w in raw["weeks"]), str(raw["state"]))


def gpu_orders(records: Mapping[str, Any]) -> tuple[str, ...]:
    """The orders the rehearsal compares within the GPU tolerance."""
    return tuple(name for name, entry in records.items() if entry["within"] == "gpu_within")


def parse_eval_settings(raw: Mapping[str, Any]) -> EvalSettings:
    """The settings as written (checked by check_eval_settings)."""
    predictions = raw["predictions"]
    rehearsal = raw["rehearsal"]
    gate = raw["gate"]
    return EvalSettings(
        rehearsal=read_run(raw["runs"]["rehearsal"]), t=read_run(raw["runs"]["t"]),
        predictions_state=str(raw["predictions_state"]), v1_state=str(raw["v1_state"]),
        k=int(raw["k"]), slices=tuple(str(s) for s in raw["slices"]),
        orders=tuple(str(o) for o in raw["orders"]), stages=tuple(str(s) for s in raw["stages"]),
        predictions=tuple(
            Prediction(name, str(p["first"]), str(p["second"]), float(p["low"]), float(p["high"]))
            for name, p in predictions.items() if name != "author"
        ),
        predictions_author=str(predictions["author"]),
        descriptions=tuple(
            Description(name, str(d["first"]), str(d["second"]), float(d["margin"]),
                        int(d["weeks"]))
            for name, d in raw["descriptions"].items()
        ),
        kaggle_first_choice=str(raw["kaggle"]["first_choice"]),
        kaggle_otherwise=str(raw["kaggle"]["otherwise"]),
        exact_within=float(rehearsal["exact_within"]), gpu_within=float(rehearsal["gpu_within"]),
        gpu_orders=gpu_orders(rehearsal["records"]),
        gate=GateSettings(
            fingerprint_entries=tuple(str(e) for e in gate["fingerprint_entries"]),
            rehearsal_table=str(gate["rehearsal_table"]), access_table=str(gate["access_table"]),
            result_table=str(gate["result_table"]), purpose=str(gate["purpose"]),
        ),
    )  # fmt: skip


def check_eval_settings(settings: EvalSettings) -> None:
    """The orders, stages and slices are the module's; predictions and descriptions name orders.

    Raises:
        ValueError: Otherwise.
    """
    if settings.orders != ORDERS or settings.stages != STAGES or settings.slices != SLICES:
        raise ValueError("configs/v2/final_eval.yaml lists other orders, stages or slices")
    named = [(p.first, p.second) for p in settings.predictions]
    named += [(d.first, d.second) for d in settings.descriptions]
    named.append((settings.kaggle_first_choice, settings.kaggle_otherwise))
    unknown = sorted({name for pair in named for name in pair if name not in ORDERS})
    if unknown:
        raise ValueError(f"the predictions or descriptions name unknown orders {unknown}")
    if "docs" in settings.gate.fingerprint_entries or "tests" in settings.gate.fingerprint_entries:
        raise ValueError("the fingerprint covers the code and the configs, not docs or tests")


def load_eval_settings(path: Path) -> EvalSettings:
    """Read and check configs/v2/final_eval.yaml."""
    settings = parse_eval_settings(yaml.safe_load(path.read_text(encoding="utf-8")))
    check_eval_settings(settings)
    return settings
