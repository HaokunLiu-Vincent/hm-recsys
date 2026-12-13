"""configs/v2/kaggle.yaml read into dataclasses (v2-s5-m2; docs/proposal.md §5.15).

The config is committed before m2's first job and never extended after a result. Loading it
checks the sha256 of the three locks and of the two frozen configs of stage 5
(configs/v2/final_test.yaml and configs/v2/final_eval.yaml), which m2 does not edit.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from hmrec.final_test.settings import Checked, check_committed, checked_files

SHARD_PART, DCN_PART = "shard-", "dcn-"


@dataclass(frozen=True)
class KaggleWeek:
    """The Kaggle week K.

    Attributes:
        name: "K".
        phase: "K" (a phase no label door knows).
        anchor: Its first day (2020-09-23); history is every purchase before it.
        label_end: The last day Kaggle scores (2020-09-29); no label of it exists in the data.
        window: The four training weeks before it (T1-T4).
        query_id_base: query_id = query_id_base + customer_idx.
    """

    name: str
    phase: str
    anchor: date
    label_end: date
    window: tuple[str, ...]
    query_id_base: int


@dataclass(frozen=True)
class Tolerance:
    """tol = relative x max(floor, |m0's value|) (the user's rule of 2026-12-14)."""

    relative: float
    floor: float


@dataclass(frozen=True)
class Rehearsal:
    """The rehearsal at T4's anchor (configs/v2/kaggle.yaml, rehearsal).

    Attributes:
        week: "R".
        anchor: T4's anchor (2020-09-16).
        shards: R01, R02.
        customers_of: The K shards whose customers they hold (K01, K02).
        t4_buyers: T4's buyers among them (7,698).
        min_t4_buyers: At least this many must be compared (5,000).
        query_id_base: query_id = query_id_base + customer_idx.
        tolerance: The inputs' tolerance.
        float_sum_columns: The four float-sum columns.
        min_same_top12_share: The least share of identical Top-12s (0.99).
        dcnv2_tolerance: The lock's relative tolerance of DCNv2's scores.
    """

    week: str
    anchor: date
    shards: tuple[str, ...]
    customers_of: tuple[str, ...]
    t4_buyers: int
    min_t4_buyers: int
    query_id_base: int
    tolerance: Tolerance
    float_sum_columns: tuple[str, ...]
    min_same_top12_share: float
    dcnv2_tolerance: float


@dataclass(frozen=True)
class KPart:
    """One part of m2: its machine ("cpu" or "gpu") and the parts it waits for."""

    name: str
    machine: str
    after: tuple[str, ...]


@dataclass(frozen=True)
class Verdict:
    """How the Kaggle scores are read (the user's decision 2 of 2026-12-14).

    Attributes:
        above: d at least this is "above on the Kaggle week".
        below: d at most this is "below on the Kaggle week".
        texts: The three readings' texts (above, tied, below).
        pairs: name -> (first, second).
        v1_private: v1's recorded Private score.
        v1_public: v1's recorded Public score.
        predictions: name -> (low, high) of the advisor's predictions of d.
    """

    above: float
    below: float
    texts: Mapping[str, str]
    pairs: Mapping[str, tuple[str, str]]
    v1_private: float
    v1_public: float
    predictions: Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class KaggleSettings:
    """configs/v2/kaggle.yaml (see the file's comments)."""

    milestone: str
    state: str
    read_states: Mapping[str, str]
    locks: tuple[Checked, ...]
    frozen_configs: tuple[Checked, ...]
    week: KaggleWeek
    customers: int
    without_purchase: int
    articles: int
    shard_count: int
    shard_size: int
    submissions: Mapping[str, str]
    submission_folder: str
    top_k: int
    rehearsal: Rehearsal
    r5_check: tuple[str, int, int]
    new_article_days: int
    verdict: Verdict
    parts: Mapping[str, KPart]
    machine: str
    gpu_machine: str
    labels_purposes: Mapping[str, str]
    cap_usd: float

    def shard_names(self) -> tuple[str, ...]:
        """K01 ... K18."""
        return tuple(f"{self.week.name}{index:02d}" for index in range(1, self.shard_count + 1))

    def shard_range(self, shard: str) -> tuple[int, int]:
        """The shard's customers: customer_idx in [first, end).

        A rehearsal shard (R01, R02) holds the customers of the K shard it names.

        Raises:
            ValueError: For a name that is no shard.
        """
        if shard in self.rehearsal.shards:
            shard = self.rehearsal.customers_of[self.rehearsal.shards.index(shard)]
        if shard not in self.shard_names():
            raise ValueError(f"{shard} is not a shard of {self.shard_names()}")
        position = self.shard_names().index(shard)
        first = position * self.shard_size
        return first, min(self.customers, first + self.shard_size)

    def part(self, name: str) -> KPart:
        """A part by its name.

        Raises:
            ValueError: If the config names no such part.
        """
        if name not in self.parts:
            raise ValueError(f"configs/v2/kaggle.yaml names no part {name!r}")
        return self.parts[name]


def read_week(raw: Mapping[str, Any]) -> KaggleWeek:
    """The week block."""
    return KaggleWeek(
        name=str(raw["name"]),
        phase=str(raw["phase"]),
        anchor=raw["anchor"],
        label_end=raw["label_end"],
        window=tuple(raw["window"]),
        query_id_base=int(raw["query_id_base"]),
    )


def read_rehearsal(raw: Mapping[str, Any]) -> Rehearsal:
    """The rehearsal block."""
    tolerance = raw["tolerance"]
    return Rehearsal(
        week=str(raw["week"]),
        anchor=raw["anchor"],
        shards=tuple(raw["shards"]),
        customers_of=tuple(raw["customers_of"]),
        t4_buyers=int(raw["t4_buyers"]),
        min_t4_buyers=int(raw["min_t4_buyers"]),
        query_id_base=int(raw["query_id_base"]),
        tolerance=Tolerance(float(tolerance["relative"]), float(tolerance["floor"])),
        float_sum_columns=tuple(raw["float_sum_columns"]),
        min_same_top12_share=float(raw["min_same_top12_share"]),
        dcnv2_tolerance=float(raw["dcnv2_tolerance"]),
    )


def read_verdict(raw: Mapping[str, Any]) -> Verdict:
    """The verdict block."""
    readings = raw["readings"]
    texts = {name: str(entry["text"]) for name, entry in readings.items()}
    pairs = {
        name: (str(entry["first"]), str(entry["second"])) for name, entry in raw["pairs"].items()
    }
    predictions = {
        name: (float(entry["low"]), float(entry["high"]))
        for name, entry in raw["predictions"].items()
        if name != "author"
    }
    return Verdict(
        above=float(readings["above"]["at_least"]),
        below=float(readings["below"]["at_most"]),
        texts=texts,
        pairs=pairs,
        v1_private=float(raw["v1_recorded"]["private"]),
        v1_public=float(raw["v1_recorded"]["public"]),
        predictions=predictions,
    )


def expand_parts(raw: Mapping[str, Any], shards: tuple[str, ...]) -> dict[str, KPart]:
    """Every part, the shards' parts written out.

    The config lists the first shard's two parts (shard-K01, dcn-K01) and says the other shards
    run after K01's plan check: each other shard's CPU part waits for K01's two parts (the plan
    check itself is the laptop's, plan_checks.csv), its DCNv2 part for its CPU part and dcn-K;
    the submission waits for every shard's DCNv2 part.
    """
    parts: dict[str, KPart] = {}
    for name, entry in raw.items():
        if not isinstance(entry, Mapping):
            continue
        parts[name] = KPart(name, str(entry["machine"]), tuple(entry["after"]))
    first = shards[0]
    for shard in shards[1:]:
        parts[f"{SHARD_PART}{shard}"] = KPart(
            f"{SHARD_PART}{shard}", "cpu", (f"{SHARD_PART}{first}", f"{DCN_PART}{first}")
        )
        parts[f"{DCN_PART}{shard}"] = KPart(
            f"{DCN_PART}{shard}", "gpu", (f"{SHARD_PART}{shard}", "dcn-K")
        )
    submission = parts.pop("submission")
    after = tuple(f"{DCN_PART}{shard}" for shard in shards)
    parts["submission"] = KPart(submission.name, submission.machine, after)
    return parts


def parse_settings(raw: Mapping[str, Any]) -> KaggleSettings:
    """The config's blocks (no file is checked here)."""
    week = read_week(raw["week"])
    shards = raw["shards"]
    names = tuple(f"{week.name}{index:02d}" for index in range(1, int(shards["count"]) + 1))
    check = raw["r5_check"]
    return KaggleSettings(
        milestone=str(raw["milestone"]),
        state=str(raw["state"]),
        read_states=dict(raw["read_states"]),
        locks=checked_files(raw["locks"]),
        frozen_configs=checked_files(raw["frozen_configs"]),
        week=week,
        customers=int(raw["customers"]["count"]),
        without_purchase=int(raw["customers"]["without_purchase_before_anchor"]),
        articles=int(raw["articles"]["count"]),
        shard_count=int(shards["count"]),
        shard_size=int(shards["size"]),
        submissions={
            "blend": str(raw["submissions"]["blend"]),
            "lightgbm": str(raw["submissions"]["lightgbm"]),
        },
        submission_folder=str(raw["submissions"]["folder"]),
        top_k=int(raw["submissions"]["top_k"]),
        rehearsal=read_rehearsal(raw["rehearsal"]),
        r5_check=(str(check["shard"]), int(check["sampled_rows"]), int(check["seed"])),
        new_article_days=int(raw["label_free_table"]["new_article_days"]),
        verdict=read_verdict(raw["verdict"]),
        parts=expand_parts(raw["parts"], names),
        machine=str(raw["machine"]),
        gpu_machine=str(raw["gpu_machine"]),
        labels_purposes=dict(raw["labels_purposes"]),
        cap_usd=float(raw["cap_usd"]),
    )


def check_shards(settings: KaggleSettings) -> None:
    """The shards cover every customer once, and the rehearsal's shards are K shards.

    Raises:
        ValueError: Otherwise.
    """
    if settings.shard_count * settings.shard_size < settings.customers:
        raise ValueError("the shards do not cover every customer")
    if (settings.shard_count - 1) * settings.shard_size >= settings.customers:
        raise ValueError("the last shard would be empty")
    unknown = set(settings.rehearsal.customers_of) - set(settings.shard_names())
    if unknown or len(settings.rehearsal.shards) != len(settings.rehearsal.customers_of):
        raise ValueError(f"the rehearsal's shards name no K shards: {sorted(unknown)}")


def load_kaggle_settings(path: Path, project_root: Path) -> KaggleSettings:
    """Read configs/v2/kaggle.yaml and check the locks' and frozen configs' sha256.

    Raises:
        ValueError: If a checked file changed, or the shards do not cover the customers.
    """
    settings = parse_settings(yaml.safe_load(path.read_text(encoding="utf-8")))
    check_committed(project_root, settings.locks)
    check_committed(project_root, settings.frozen_configs)
    check_shards(settings)
    return settings
