"""The settings of v2-s3-m0 (docs/proposal.md §5.7): configs/v2/preranking.yaml.

The table's columns are configs/v2/preranking_columns.yaml (hmrec.preranking.columns); the
candidates, their channels, quotas and depths come from the lock (configs/v2/recall.lock.yaml).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.data.folds import FoldManifest

D_PHASE, F_PHASE = "D", "F"


@dataclass(frozen=True)
class SamplingSettings:
    """How the training samples are drawn (seed, negatives per positive, the nested counts)."""

    seed: int
    negatives_per_positive: int
    nested: tuple[int, ...]


@dataclass(frozen=True)
class MeasureSettings:
    """The baselines' measures: RRF's k, the Ks of Recall@K, the cut and the gate ratio."""

    rrf_k: int
    ks: tuple[int, ...]
    cut: int
    gate_ratio: float


@dataclass(frozen=True)
class SliceSettings:
    """The slices and miss classes of v2-s1-m1 (days of "new", of "recent", the sale window)."""

    new_article_days: int
    recent_purchase_days: int
    sale_window_days: int


@dataclass(frozen=True)
class LightGBMTiming:
    """The plan's default LightGBM arm, timed (objective, leaves, trees, rate, seed, codes)."""

    objective: str
    num_leaves: int
    num_trees: int
    learning_rate: float
    seed: int
    categorical: tuple[str, ...]


@dataclass(frozen=True)
class ColdMlpSettings:
    """The COLD-MLP arm with the reference repository's settings (see the config)."""

    category_columns: tuple[str, ...]
    category_embedding_dim: int
    se_reduction: int
    hidden_dims: tuple[int, ...]
    dropout: float
    listwise_weight: float
    learning_rate: float
    weight_decay: float
    epochs: int
    batch_rows: int
    score_batch_rows: int
    clip: float
    seed: int
    read_block_rows: int


@dataclass(frozen=True)
class TimingSettings:
    """The unit-time runs: the target, its training weeks, the negatives, the groups, the arms."""

    target: str
    train_weeks: tuple[str, ...]
    negatives_per_positive: int
    groups: tuple[str, ...]
    lightgbm: LightGBMTiming
    cold_mlp: ColdMlpSettings
    cpu_epochs: int


@dataclass(frozen=True)
class PrerankSettings:
    """configs/v2/preranking.yaml (see its comments)."""

    state: str
    candidates_state: str
    d_weeks: tuple[str, ...]
    f_weeks: tuple[str, ...]
    sample_weeks: tuple[str, ...]
    r12_chain_weeks: tuple[str, ...]
    query_chunk_size: int
    pair_chunk_size: int
    sampling: SamplingSettings
    measures: MeasureSettings
    slices: SliceSettings
    dot_relative_tolerance: float
    lock_relative_tolerance: float
    timing: TimingSettings

    @property
    def weeks(self) -> tuple[str, ...]:
        """Every week of the milestone: the D weeks, then the F weeks."""
        return (*self.d_weeks, *self.f_weeks)

    def is_d_week(self, week: str) -> bool:
        """True for a D week (sampled rows only), False for an F week (the full table).

        Raises:
            ValueError: If the week is neither.
        """
        if week in self.d_weeks:
            return True
        if week in self.f_weeks:
            return False
        raise ValueError(f"v2-s3-m0 works on {self.weeks}, not {week}")

    def check_weeks(self, manifest: FoldManifest) -> None:
        """The D weeks are D weeks, the F weeks F weeks, and every other list is inside them.

        No V or T week is named anywhere: stage 3 reads no label of a V or T week.

        Raises:
            ValueError: Otherwise.
        """
        wrong = [w for w in self.d_weeks if manifest.get(w).phase != D_PHASE]
        wrong += [w for w in self.f_weeks if manifest.get(w).phase != F_PHASE]
        outside = set(self.sample_weeks) | set(self.timing.train_weeks) | {self.timing.target}
        outside |= set(self.r12_chain_weeks)
        outside -= set(self.weeks)
        if wrong or outside:
            raise ValueError(f"weeks of the wrong phase {wrong} or outside the milestone {outside}")


def positive_int(raw: Mapping[str, Any], key: str) -> int:
    """raw[key] as an int above 0.

    Raises:
        ValueError: If it is not positive.
    """
    value = int(raw[key])
    if value <= 0:
        raise ValueError(f"{key} must be positive, got {value}")
    return value


def names(raw: Sequence[Any]) -> tuple[str, ...]:
    """A list of names as a tuple of str."""
    return tuple(str(item) for item in raw)


def sampling_settings(raw: Mapping[str, Any]) -> SamplingSettings:
    """The sampling section; the nested counts must be increasing and below the maximum.

    Raises:
        ValueError: Otherwise.
    """
    most = positive_int(raw, "negatives_per_positive")
    nested = tuple(int(value) for value in raw["nested"])
    if list(nested) != sorted(set(nested)) or any(not 0 < value < most for value in nested):
        raise ValueError(f"the nested counts {nested} must increase within (0, {most})")
    return SamplingSettings(int(raw["seed"]), most, nested)


def timing_settings(raw: Mapping[str, Any]) -> TimingSettings:
    """The timing section."""
    lgb = raw["lightgbm"]
    cold = raw["cold_mlp"]
    return TimingSettings(
        target=str(raw["target"]), train_weeks=names(raw["train_weeks"]),
        negatives_per_positive=positive_int(raw, "negatives_per_positive"),
        groups=names(raw["groups"]),
        lightgbm=LightGBMTiming(
            str(lgb["objective"]), positive_int(lgb, "num_leaves"), positive_int(lgb, "num_trees"),
            float(lgb["learning_rate"]), int(lgb["seed"]), names(lgb["categorical"]),
        ),
        cold_mlp=ColdMlpSettings(
            names(cold["category_columns"]), positive_int(cold, "category_embedding_dim"),
            positive_int(cold, "se_reduction"), tuple(int(v) for v in cold["hidden_dims"]),
            float(cold["dropout"]), float(cold["listwise_weight"]),
            float(cold["learning_rate"]), float(cold["weight_decay"]),
            positive_int(cold, "epochs"), positive_int(cold, "batch_rows"),
            positive_int(cold, "score_batch_rows"), float(cold["clip"]), int(cold["seed"]),
            positive_int(cold, "read_block_rows"),
        ),
        cpu_epochs=positive_int(raw, "cpu_epochs"),
    )  # fmt: skip


def load_prerank_settings(path: Path) -> PrerankSettings:
    """Read configs/v2/preranking.yaml.

    Raises:
        ValueError: If a count is not positive, the nested counts are wrong, the cut is not a
            K of the measures, or the gate ratio is not in (0, 1].
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    measures = raw["measures"]
    ks = tuple(int(k) for k in measures["ks"])
    cut, ratio = positive_int(measures, "cut"), float(measures["gate_ratio"])
    if cut not in ks or not 0 < ratio <= 1:
        raise ValueError(f"the cut {cut} must be a K of {ks} and the gate ratio in (0, 1]")
    slices, checks = raw["slices"], raw["checks"]
    return PrerankSettings(
        state=str(raw["state"]), candidates_state=str(raw["candidates_state"]),
        d_weeks=names(raw["d_weeks"]), f_weeks=names(raw["f_weeks"]),
        sample_weeks=names(raw["sample_weeks"]), r12_chain_weeks=names(raw["r12_chain_weeks"]),
        query_chunk_size=positive_int(raw, "query_chunk_size"),
        pair_chunk_size=positive_int(raw, "pair_chunk_size"),
        sampling=sampling_settings(raw["sampling"]),
        measures=MeasureSettings(positive_int(measures, "rrf_k"), ks, cut, ratio),
        slices=SliceSettings(
            positive_int(slices, "new_article_days"), positive_int(slices, "recent_purchase_days"),
            positive_int(slices, "sale_window_days"),
        ),
        dot_relative_tolerance=float(checks["dot_relative_tolerance"]),
        lock_relative_tolerance=float(checks["lock_relative_tolerance"]),
        timing=timing_settings(raw["timing"]),
    )  # fmt: skip
