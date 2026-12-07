"""The settings of v2-s4-m0 (docs/proposal.md §5.10): configs/v2/ranking.yaml.

The wide table's columns are configs/v2/ranking_columns.yaml (hmrec.ranking.columns); the
candidates, their channels, quotas and depths come from the recall lock, and the pre-ranker
from its lock (configs/v2/prerank.lock.yaml).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.data.folds import FoldManifest
from hmrec.preranking.settings import names, positive_int

F_PHASE, V_PHASE = "F", "V"


@dataclass(frozen=True)
class ChainSettings:
    """R12's chain: the week its start predicts, the update weeks, the weeks predicted."""

    start_predicts: str
    update_weeks: tuple[str, ...]
    predicts: tuple[str, ...]


@dataclass(frozen=True)
class VTableSettings:
    """The V weeks' tables: the depth kept, the week of the check and its two loose columns."""

    keep_depth: int
    check_week: str
    recomputed_columns: tuple[str, ...]
    recomputed_relative_tolerance: float


@dataclass(frozen=True)
class PrerankModelSettings:
    """The pre-ranker's V samples and models: sample weeks, target -> training weeks, reproduce."""

    sample_weeks: tuple[str, ...]
    targets: Mapping[str, tuple[str, ...]]
    reproduce: str


@dataclass(frozen=True)
class WideChecks:
    """The wide table's checks (see the config)."""

    shared_with_prerank_table: tuple[str, ...]
    pop_bucket_relative_tolerance: float
    unit_norm_tolerance: float
    f3_check_parts: int


@dataclass(frozen=True)
class WideSettings:
    """The wide table: v1's feature config, the history length, R8's and R10's keys, checks."""

    v1_features: str
    history_length: int
    r8: str
    r10: str
    checks: WideChecks


@dataclass(frozen=True)
class FloatSums:
    """The columns two computations may give one float32 rounding apart, and the tolerance."""

    columns: tuple[str, ...]
    relative_tolerance: float


@dataclass(frozen=True)
class SamplingSettings:
    """The ranker's samples: v1's method, its seed and the negatives per positive."""

    method: str
    seed: int
    negatives_per_positive: int


@dataclass(frozen=True)
class TimingSettings:
    """The unit time of the LightGBM ranker (see the config)."""

    target: str
    train_weeks: tuple[str, ...]
    groups: tuple[str, ...]
    num_trees: int
    record_every: int


@dataclass(frozen=True)
class BlendSettings:
    """The blend committed in m0 (the user's decision 3 of 2026-12-07); m0 does not run it."""

    arms: tuple[str, ...]
    weights: tuple[float, ...]
    normalisation: str
    tie_order: str


@dataclass(frozen=True)
class RankingSettings:
    """configs/v2/ranking.yaml (see its comments)."""

    milestone: str
    state: str
    candidates_state: str
    stage2_state: str
    prerank_state: str
    search_state: str
    prerank_lock: str
    f_weeks: tuple[str, ...]
    v_weeks: tuple[str, ...]
    panel_weeks: tuple[str, ...]
    baseline_weeks: tuple[str, ...]
    query_chunk_size: int
    pair_chunk_size: int
    float_sums: FloatSums
    chain: ChainSettings
    v_tables: VTableSettings
    prerank: PrerankModelSettings
    cut: int
    gate_ratio: float
    wide: WideSettings
    sampling: SamplingSettings
    baseline_k: int
    v1_record: Mapping[str, Any]
    new_article_days: int
    timing: TimingSettings
    blend: BlendSettings
    machine: str
    gpu_machine: str
    cap_usd: float

    def check_weeks(self, manifest: FoldManifest) -> None:
        """The week lists name only F and V weeks of the right phase, in manifest order.

        No D or T week is named: stage 4 reads no label of a T week, and m0 works on the F
        and V weeks only. Each target's training weeks are the four weeks before it.

        Raises:
            ValueError: Otherwise.
        """
        wrong = [w for w in self.f_weeks if manifest.get(w).phase != F_PHASE]
        wrong += [w for w in self.v_weeks if manifest.get(w).phase != V_PHASE]
        known = set(self.f_weeks) | set(self.v_weeks)
        named = set(self.panel_weeks) | set(self.baseline_weeks) | set(self.prerank.sample_weeks)
        named |= set(self.chain.update_weeks) | set(self.chain.predicts)
        named |= {self.v_tables.check_week, self.prerank.reproduce, self.timing.target}
        named |= set(self.timing.train_weeks) | set(self.prerank.targets)
        for weeks in self.prerank.targets.values():
            named |= set(weeks)
        if wrong or named - known:
            raise ValueError(f"weeks of the wrong phase {wrong} or outside F and V {named - known}")
        order = [fold.name for fold in manifest.folds]
        for target, weeks in self.prerank.targets.items():
            start = order.index(target)
            if tuple(weeks) != tuple(order[start - 4 : start]):
                raise ValueError(f"{target} trains on the four weeks before it, not on {weeks}")
        chain = [order[order.index(week) + 1] for week in self.chain.update_weeks]
        if tuple(chain) != self.chain.predicts:
            raise ValueError(f"the chain's updates {self.chain.update_weeks} predict {chain}")


def week_targets(raw: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """Target -> its training weeks, in the config's order."""
    return {str(target): names(weeks) for target, weeks in raw.items()}


def load_ranking_settings(path: Path) -> RankingSettings:
    """Read configs/v2/ranking.yaml.

    Raises:
        ValueError: If a count is not positive, a tolerance not in (0, 1), the gate ratio not in
            (0, 1], or the blend's weights do not sum to 1.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    tables, prerank, wide = raw["v_tables"], raw["prerank"], raw["wide_table"]
    checks, timing, blend = wide["checks"], raw["timing"], raw["blend"]
    tolerance = float(tables["recomputed_relative_tolerance"])
    sums = FloatSums(names(raw["float_sums"]["columns"]),
                     float(raw["float_sums"]["relative_tolerance"]))  # fmt: skip
    gate_ratio = float(raw["panels"]["gate_ratio"])
    weights = tuple(float(weight) for weight in blend["weights"])
    if not 0 < tolerance < 1 or not 0 < sums.relative_tolerance < 1:
        raise ValueError("a check's tolerance must be in (0, 1)")
    if not 0 < gate_ratio <= 1 or abs(sum(weights) - 1.0) > 1e-12:
        raise ValueError("the gate ratio or the blend's weights are out of range")
    return RankingSettings(
        milestone=str(raw["milestone"]), state=str(raw["state"]),
        candidates_state=str(raw["candidates_state"]), stage2_state=str(raw["stage2_state"]),
        prerank_state=str(raw["prerank_state"]), search_state=str(raw["search_state"]),
        prerank_lock=str(raw["prerank_lock"]),
        f_weeks=names(raw["weeks"]["f_weeks"]), v_weeks=names(raw["weeks"]["v_weeks"]),
        panel_weeks=names(raw["weeks"]["panel_weeks"]),
        baseline_weeks=names(raw["weeks"]["baseline_weeks"]),
        query_chunk_size=positive_int(raw, "query_chunk_size"),
        pair_chunk_size=positive_int(raw, "pair_chunk_size"), float_sums=sums,
        chain=ChainSettings(str(raw["r12_chain"]["start_predicts"]),
                            names(raw["r12_chain"]["update_weeks"]),
                            names(raw["r12_chain"]["predicts"])),
        v_tables=VTableSettings(positive_int(tables, "keep_depth"), str(tables["check_week"]),
                                names(tables["recomputed_columns"]), tolerance),
        prerank=PrerankModelSettings(names(prerank["sample_weeks"]),
                                     week_targets(prerank["targets"]), str(prerank["reproduce"])),
        cut=positive_int(raw["panels"], "cut"), gate_ratio=gate_ratio,
        wide=WideSettings(
            str(wide["v1_features"]), positive_int(wide, "history_length"), str(wide["r8"]),
            str(wide["r10"]),
            WideChecks(names(checks["shared_with_prerank_table"]),
                       float(checks["pop_bucket_relative_tolerance"]),
                       float(checks["unit_norm_tolerance"]),
                       positive_int(checks, "f3_check_parts")),
        ),
        sampling=SamplingSettings(str(raw["sampling"]["method"]), int(raw["sampling"]["seed"]),
                                  positive_int(raw["sampling"], "negatives_per_positive")),
        baseline_k=positive_int(raw["baselines"], "k"), v1_record=raw["baselines"]["v1_record"],
        new_article_days=positive_int(raw["slices"], "new_article_days"),
        timing=TimingSettings(str(timing["target"]), names(timing["train_weeks"]),
                              names(timing["groups"]), positive_int(timing, "num_trees"),
                              positive_int(timing, "record_every")),
        blend=BlendSettings(names(blend["arms"]), weights, str(blend["normalisation"]),
                            str(blend["tie_order"])),
        machine=str(raw["machine"]), gpu_machine=str(raw["gpu_machine"]),
        cap_usd=float(raw["cap_usd"]),
    )  # fmt: skip
