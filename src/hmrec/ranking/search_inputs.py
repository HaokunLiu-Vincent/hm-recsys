"""The inputs of a run of v2-s4-m1's search: training rows, features, z-scores (§5.11).

docs/proposal.md §5.11; configs/v2/ranking_search.yaml. Everything is read from m0's state
(states/s4m0-ranking, read only), each folder checked against its record first:

    wide      ranking/{week}/wide/: one part per chunk of queries, every row of the week's panel
              (300 a query), sorted by (query_id, article_idx), configs/v2/ranking_columns.yaml
    samples   ranking/{week}/samples/: the same parts, row for row: label, query_positives,
              negative_order (hmrec.ranking.samples)

A run's training rows of a week are one reading of the samples:

    negatives n   positives, and negatives with negative_order < n x query_positives (v1's
                  sampling: min(negatives, n x positives) a query)
    whole panel   every row of a query with a positive in its panel

A query without a positive gives no row. The index pass reads only the samples and the wide
keys (and checks that they are aligned); the values are read part by part when LightGBM asks
(hmrec.ranking.lgb_search), so the raw rows are never held whole.

THE READER: every column is read raw, cast to float32 (the int16 category codes are exact). In
S2b (and in a run that takes its value) each continuous upstream score among the run's columns
gets one ADDED column, "<name>__zq", its z-score within the query over the panel's rows:

    z = (x - mean_q) / std_q    over the query's non-NaN values of x in its panel (every row of
                                the wide part, not only the sampled rows), std the population std
    z = NaN where x is NaN; z = 0 for every row of a query whose non-NaN values are all equal

The z-scores are computed in float64 and stored as float32. A part holds whole queries, so a
query's panel is always within one part.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.r6_search.records import verified_folder
from hmrec.ranking.columns import KEYS, QUERY_ID, WideColumns
from hmrec.ranking.context import RankingRun
from hmrec.ranking.samples import LABEL, negatives_mask, same_keys, whole_panel_mask
from hmrec.ranking.search_settings import RunConfig, SearchSettings
from hmrec.union_search.parts import part_files

WIDE, SAMPLES = "wide", "samples"
PRERANK_RANK = "prerank_rank"


@dataclass(frozen=True)
class Features:
    """The columns a run reads.

    Attributes:
        raw: The wide table's columns of the run's groups, in the table's order.
        zscored: The raw columns that get an added z-score (S2b), in the settings' order.
        suffix: The suffix of an added column.
    """

    raw: tuple[str, ...]
    zscored: tuple[str, ...]
    suffix: str

    @property
    def names(self) -> tuple[str, ...]:
        """The model's columns: the raw ones, then the added z-scores."""
        return (*self.raw, *(f"{name}{self.suffix}" for name in self.zscored))


def features_of(columns: WideColumns, config: RunConfig, settings: SearchSettings) -> Features:
    """The columns of a run's configuration (its groups, and S2b's z-scores if it has them)."""
    raw = columns.of_groups(config.groups)
    zscored = (
        tuple(name for name in settings.zscore_columns if name in raw) if config.zscore else ()
    )
    return Features(raw, zscored, settings.zscore_suffix)


def categorical_positions(features: Features, categorical: Sequence[str]) -> list[int]:
    """The positions of the categorical codes among the model's columns."""
    names = list(features.names)
    return [names.index(name) for name in categorical if name in names]


def with_zscores(frame: pl.DataFrame, names: Sequence[str], suffix: str) -> pl.DataFrame:
    """The frame with one added z-score column per name (see the module docstring).

    Args:
        frame: Rows of whole queries, with query_id and the columns `names` (NaN = missing).
        names: The columns to standardise within the query.
        suffix: The added columns' suffix.
    """
    added = []
    for name in names:
        value = pl.col(name).cast(pl.Float64)
        # NaN -> null, so that the window's mean, std, min and max skip the missing values.
        present = pl.when(value.is_nan()).then(None).otherwise(value)
        mean = present.mean().over(QUERY_ID)
        std = present.std(ddof=0).over(QUERY_ID)
        equal = present.min().over(QUERY_ID) == present.max().over(QUERY_ID)
        zscore = (
            pl.when(value.is_nan()).then(float("nan"))
            .when(equal).then(0.0)
            .otherwise((value - mean) / std)
        )  # fmt: skip
        added.append(zscore.cast(pl.Float32).alias(f"{name}{suffix}"))
    return frame.with_columns(added)


def frame_values(frame: pl.DataFrame, features: Features) -> np.ndarray:
    """float32 [rows, F]: the model's columns of rows of whole queries (z-scores added here)."""
    if features.zscored:
        frame = with_zscores(frame, features.zscored, features.suffix)
    return np.ascontiguousarray(frame.select(features.names).cast(pl.Float32).to_numpy())


def week_parts(m0: RankingRun, week: str) -> list[tuple[Path, Path]]:
    """The week's (wide part, sample part) pairs, each folder checked against its record.

    Raises:
        ValueError: If the two folders hold another number of parts.
    """
    wide = part_files(verified_folder(m0.paths.ranking_output_dir(week, WIDE)))
    samples = part_files(verified_folder(m0.paths.ranking_output_dir(week, SAMPLES)))
    if len(wide) != len(samples):
        raise ValueError(f"{week}: {len(wide)} wide parts against {len(samples)} sample parts")
    return list(zip(wide, samples, strict=True))


def target_parts(m0: RankingRun, week: str) -> list[Path]:
    """The target week's wide parts (its whole panel), the folder checked against its record."""
    return part_files(verified_folder(m0.paths.ranking_output_dir(week, WIDE)))


def sample_mask(negatives: int | None) -> pl.Expr:
    """The rows of a reading of the samples: n negatives per positive, or the whole panel."""
    return whole_panel_mask() if negatives is None else negatives_mask(negatives)


@dataclass(frozen=True)
class TrainingPart:
    """One part of a training week: its wide part, its sample part, its kept rows."""

    wide: Path
    sample: Path
    rows: int


@dataclass(frozen=True)
class TrainingIndex:
    """The training rows of a target, without their values.

    Attributes:
        parts: The parts, week by week in the target's order, then part by part.
        labels: float32 [rows]: 1 for a bought pair.
        query_ids: int32 [rows]: the rows' queries (each query's rows are consecutive).
        negatives: The reading (None: the whole panel).
    """

    parts: tuple[TrainingPart, ...]
    labels: np.ndarray
    query_ids: np.ndarray
    negatives: int | None

    @property
    def rows(self) -> int:
        """The training rows."""
        return int(self.labels.size)

    def groups(self) -> np.ndarray:
        """int32 [queries]: the rows of each query, in order (LightGBM's group)."""
        starts = np.flatnonzero(np.r_[True, self.query_ids[1:] != self.query_ids[:-1]])
        return np.diff(np.r_[starts, self.query_ids.size]).astype(np.int32)


def read_index(m0: RankingRun, weeks: Sequence[str], negatives: int | None) -> TrainingIndex:
    """The training rows of the weeks (see the module docstring).

    Raises:
        ValueError: If a sample part is not aligned with its wide part, or the rows hold no
            positive.
    """
    return index_of([(week, week_parts(m0, week)) for week in weeks], negatives)


def index_of(
    weeks: Sequence[tuple[str, Sequence[tuple[Path, Path]]]], negatives: int | None
) -> TrainingIndex:
    """The training rows of (week, its (wide part, sample part) pairs), in the given order.

    read_index gives it m0's folders; v2-s4-m2 gives it their local copies.

    Raises:
        ValueError: If a sample part is not aligned with its wide part, or the rows hold no
            positive.
    """
    parts, labels, queries = [], [], []
    for week, pairs in weeks:
        for wide, sample in pairs:
            frame = pl.read_parquet(sample)
            if not same_keys(frame, pl.read_parquet(wide, columns=list(KEYS))):
                raise ValueError(f"{week} {sample.name}: not aligned with the wide part")
            kept = frame.filter(sample_mask(negatives))
            parts.append(TrainingPart(wide, sample, kept.height))
            labels.append(kept[LABEL].to_numpy().astype(np.float32))
            queries.append(kept[QUERY_ID].to_numpy().astype(np.int32))
    label_array = np.concatenate(labels)
    if not label_array.any():
        raise ValueError(f"the training rows of {[week for week, _ in weeks]} hold no positive")
    return TrainingIndex(tuple(parts), label_array, np.concatenate(queries), negatives)


def part_values(part: TrainingPart, features: Features, negatives: int | None) -> np.ndarray:
    """float32 [kept rows, F]: one part's training rows (z-scores over the whole panel first).

    Raises:
        ValueError: If the part holds another number of kept rows than the index found.
    """
    wide = pl.read_parquet(part.wide, columns=[*KEYS, *features.raw])
    if features.zscored:
        wide = with_zscores(wide, features.zscored, features.suffix)
    keep = pl.read_parquet(part.sample).select(sample_mask(negatives)).to_series()
    values = np.ascontiguousarray(
        wide.filter(keep).select(features.names).cast(pl.Float32).to_numpy()
    )
    if values.shape[0] != part.rows:
        raise ValueError(f"{part.wide.name}: {values.shape[0]} rows, the index has {part.rows}")
    return values


def read_target_part(path: Path, features: Features) -> tuple[pl.DataFrame, np.ndarray]:
    """A target part's keys with prerank_rank, and float32 [rows, F] of the model's columns."""
    columns = list(dict.fromkeys([*KEYS, PRERANK_RANK, *features.raw]))
    frame = pl.read_parquet(path, columns=columns)
    return frame.select(*KEYS, PRERANK_RANK), frame_values(frame, features)
