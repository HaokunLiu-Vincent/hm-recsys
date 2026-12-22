"""The score sources as feature producers: what is measured (v2-s6-m3, part D).

seq_dot (R12), icf_pair_score (R4), tt_dot (R6) and wals_dot (R5) feed both rankers. R4 and R12 are
in no candidate list, so no channel's recall watches them. configs/v2/score_sources.yaml defines
what is measured, fixed before any history was read; this module computes it from committed files,
for a tick (hmrec.tick_v2.score_signals) and for the kept weeks (hmrec.kept_weeks) with the same
functions:

    update        the vectors of the tick's week against the week before's: broken vectors, the item
                  factors' norm, the cosine of an article's vector before and after, the overlap of
                  its nearest neighbours (R4: of its neighbour list)
    distribution  the histogram of each column over a pre-ranking table, and its PSI
    strength      Recall@300 of a week's candidates ordered by one score alone (labels passed in)

This module imports numpy and polars, neither torch nor lightgbm, and reads no label.
"""

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from hmrec.data.asof import history_window
from hmrec.paths import ProjectPaths
from hmrec.preranking.columns import ARTICLE_IDX, DEPTH, QUERY_ID
from hmrec.tick_v2.read_once import read_checked, recorded_files
from hmrec.vectors import ITEM_INDEX_FILE, ITEM_VECTORS_FILE, USER_VECTORS_FILE, lookup_rows

R6, R12, R5, R4 = "r6", "r12", "r5", "r4"
ABOVE, BELOW, BOTH = "above", "below", "both"
SEED_IDX, NEIGHBOR_IDX, SIMILARITY = "seed_idx", "neighbor_idx", "similarity"
NEIGHBORS_FILE = "neighbors.parquet"


# ---------------------------------------------------------------- the definitions


@dataclass(frozen=True)
class Probe:
    """The articles compared and their neighbours (update.probe).

    Attributes:
        days: The purchases that choose them: [anchor - days, anchor).
        articles: How many articles, the most purchased first.
        neighbours: How many nearest neighbours of each.
    """

    days: int
    articles: int
    neighbours: int


@dataclass(frozen=True)
class Definitions:
    """configs/v2/score_sources.yaml.

    Attributes:
        raw: The whole document (the history's folders are read where they are used).
        columns: Source -> its column ("r12" -> "seq_dot").
        probe: The articles compared.
        norm_tolerance: How far from 1 the norm of an R6 or R12 vector may be.
        worse: Signal name without its source ("item_cosine") -> the side that means worse.
        update_sources: Signal name -> its sources.
        bins: The bins of the PSI.
        psi_floor: The least share of a bin.
        strength_k: The K of the strength's recall.
        strength_drop: Its rule: the largest relative drop below the mean.
        strength_weeks: Its rule: how many weeks the mean is over.
        deviations: The limits' standard deviations.
        minimum_weeks: The weeks of history a limit needs.
        psi_at_least: The smallest limit of a PSI.
        limits_file: Where the limits are, below the project root.
        depth: The tables' depth.
    """

    raw: Mapping[str, Any]
    columns: Mapping[str, str]
    probe: Probe
    norm_tolerance: float
    worse: Mapping[str, str]
    update_sources: Mapping[str, tuple[str, ...]]
    bins: int
    psi_floor: float
    strength_k: int
    strength_drop: float
    strength_weeks: int
    deviations: float
    minimum_weeks: int
    psi_at_least: float
    limits_file: str
    depth: int


def read_definitions(paths: ProjectPaths) -> Definitions:
    """Read configs/v2/score_sources.yaml.

    Raises:
        ValueError: If a signal's side is not above, below or both, or names an unknown source.
    """
    raw = yaml.safe_load(paths.score_sources_config_file.read_text(encoding="utf-8"))
    update, psi, strength, limits = raw["update"], raw["psi"], raw["strength"], raw["limits"]
    signals = {str(name): entry for name, entry in update["signals"].items()}
    columns = {str(name): str(entry["column"]) for name, entry in raw["sources"].items()}
    for name, entry in signals.items():
        if entry["worse"] not in (ABOVE, BELOW, BOTH) or not set(entry["sources"]) <= set(columns):
            raise ValueError(f"{paths.score_sources_config_file.name}: signal {name} is {entry}")
    probe = update["probe"]
    return Definitions(
        raw=raw,
        columns=columns,
        probe=Probe(int(probe["days"]), int(probe["articles"]), int(probe["neighbours"])),
        norm_tolerance=float(update["norm_tolerance"]),
        worse={**{name: str(entry["worse"]) for name, entry in signals.items()},
               "psi": str(psi["worse"])},
        update_sources={name: tuple(entry["sources"]) for name, entry in signals.items()},
        bins=int(psi["bins"]),
        psi_floor=float(psi["floor"]),
        strength_k=int(strength["k"]),
        strength_drop=float(strength["max_relative_drop"]),
        strength_weeks=int(strength["history_weeks"]),
        deviations=float(limits["deviations"]),
        minimum_weeks=int(limits["minimum_weeks"]),
        psi_at_least=float(limits["psi_at_least"]),
        limits_file=str(raw["limits_file"]),
        depth=int(raw["history"]["depth"]),
    )  # fmt: skip


# ---------------------------------------------------------------- 1. the update


@dataclass(frozen=True)
class Items:
    """The article side of a committed vectors folder.

    Attributes:
        article_idx: int32 [N], strictly increasing.
        vectors: float32 [N, D].
        broken: The vectors, articles' and customers', whose norm is not within the tolerance of 1.
    """

    article_idx: np.ndarray
    vectors: np.ndarray
    broken: int


def load_array(folder: Path, name: str) -> np.ndarray:
    """One array of a committed vectors folder, checked against the folder's record.

    Raises:
        ValueError: If the folder's record has no such file, or the file differs from it.
    """
    files = {file.path.name: file for file in recorded_files(folder)}
    if name not in files:
        raise ValueError(f"{folder.name}'s record holds no {name}")
    return np.load(io.BytesIO(read_checked(files[name])), allow_pickle=False)


def broken_count(vectors: np.ndarray, tolerance: float) -> int:
    """How many rows have an L2 norm that is not within `tolerance` of 1 (NaN counts)."""
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    return int(np.count_nonzero(~(np.abs(norms - 1.0) <= tolerance)))


def read_items(folder: Path, definitions: Definitions) -> Items:
    """The articles' vectors of a committed folder, and how many of its vectors are broken."""
    vectors = load_array(folder, ITEM_VECTORS_FILE)
    tolerance = definitions.norm_tolerance
    broken = broken_count(vectors, tolerance)
    broken += broken_count(load_array(folder, USER_VECTORS_FILE), tolerance)
    return Items(load_array(folder, ITEM_INDEX_FILE), vectors, broken)


def probe_articles(
    transactions: pl.LazyFrame, anchor: date, day_zero: date, probe: Probe
) -> np.ndarray:
    """The most purchased articles of [anchor - days, anchor): int32, sorted by article_idx.

    Ties in the number of purchase lines go to the smaller article_idx.
    """
    lines = history_window(transactions, anchor, day_zero, probe.days, [ARTICLE_IDX])
    counts = lines.group_by(ARTICLE_IDX).len().sort(["len", ARTICLE_IDX], descending=[True, False])
    return np.sort(counts.head(probe.articles)[ARTICLE_IDX].to_numpy().astype(np.int32))


def rows_of(items: Items, articles: np.ndarray) -> np.ndarray:
    """The vectors of `articles` (every one must have a vector), float64 [n, D]."""
    return items.vectors[lookup_rows(items.article_idx, articles)].astype(np.float64)


def in_both(before: Items, after: Items, probe: np.ndarray) -> np.ndarray:
    """The probe articles both weeks have a vector of.

    Raises:
        ValueError: If there are none.
    """
    kept = probe[np.isin(probe, before.article_idx) & np.isin(probe, after.article_idx)]
    if kept.size == 0:
        raise ValueError("no probe article has a vector in both weeks")
    return kept


def unit(rows: np.ndarray) -> np.ndarray:
    """The rows divided by their norms (a zero row stays zero)."""
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0)


def mean_cosine(before: Items, after: Items, probe: np.ndarray) -> float:
    """The mean cosine of a probe article's vector before and after the update."""
    kept = in_both(before, after, probe)
    cosines = (unit(rows_of(before, kept)) * unit(rows_of(after, kept))).sum(axis=1)
    return float(cosines.mean())


def nearest(items: Items, articles: np.ndarray, neighbours: int) -> np.ndarray:
    """Each article's nearest neighbours among `articles`, by cosine: int [n, neighbours].

    The article itself is not its neighbour. Ties go to the smaller article_idx (the rows are in
    its order and the sort is stable).
    """
    rows = unit(rows_of(items, articles))
    cosines = rows @ rows.T
    np.fill_diagonal(cosines, -np.inf)
    order = np.argsort(-cosines, axis=1, kind="stable")
    return articles[order[:, : min(neighbours, articles.size - 1)]]


def mean_overlap(before: Sequence[np.ndarray], after: Sequence[np.ndarray]) -> float:
    """The mean share of an article's neighbours before that are its neighbours after."""
    shares = [np.isin(old, new).mean() for old, new in zip(before, after, strict=True) if old.size]
    if not shares:
        raise ValueError("no article has a neighbour in both weeks")
    return float(np.mean(shares))


def vector_overlap(before: Items, after: Items, probe: np.ndarray, neighbours: int) -> float:
    """The neighbour overlap of a source with vectors (R6, R12, R5)."""
    kept = in_both(before, after, probe)
    # One array of neighbours per article, in both weeks.
    old, new = nearest(before, kept, neighbours), nearest(after, kept, neighbours)
    return mean_overlap(list(old), list(new))


def list_overlap(
    before: pl.DataFrame, after: pl.DataFrame, probe: np.ndarray, neighbours: int
) -> float:
    """The neighbour overlap of R4: the first `neighbours` of each probe article's own list.

    Args:
        before: The week before's kept neighbours (seed_idx, neighbor_idx, similarity).
        after: The week's.
        probe: The probe articles.
        neighbours: How many of each list, by similarity, ties to the smaller article_idx.
    """
    lists = []
    for table in (before, after):
        kept = table.filter(pl.col(SEED_IDX).is_in(pl.Series(probe).implode()))
        top = (
            kept.sort([SEED_IDX, SIMILARITY, NEIGHBOR_IDX], descending=[False, True, False])
            .group_by(SEED_IDX, maintain_order=True)
            .agg(pl.col(NEIGHBOR_IDX).head(neighbours))
        )
        lists.append(dict(zip(top[SEED_IDX].to_list(), top[NEIGHBOR_IDX].to_list(), strict=True)))
    seeds = sorted(set(lists[0]) & set(lists[1]))
    return mean_overlap(
        [np.asarray(lists[0][seed]) for seed in seeds],
        [np.asarray(lists[1][seed]) for seed in seeds],
    )


def read_neighbours(folder: Path) -> pl.DataFrame:
    """R4's kept neighbours of a committed r4_source folder (checked against its record)."""
    files = {file.path.name: file for file in recorded_files(folder)}
    return pl.read_parquet(io.BytesIO(read_checked(files[NEIGHBORS_FILE])))


def item_norm(items: Items, probe: np.ndarray) -> float:
    """The mean L2 norm of the probe articles' factors (R5)."""
    kept = probe[np.isin(probe, items.article_idx)]
    if kept.size == 0:
        raise ValueError("no probe article has a factor")
    return float(np.linalg.norm(rows_of(items, kept), axis=1).mean())


def update_values(
    before: Mapping[str, Path], after: Mapping[str, Path], probe: np.ndarray, rules: Definitions
) -> dict[str, float]:
    """Every update signal but the loss, from the two weeks' committed folders.

    Args:
        before: Source -> the week before's folder.
        after: Source -> the week's folder.
        probe: The probe articles of the week's anchor.
        rules: The definitions.

    Returns:
        "<signal>:<source>" -> value.
    """
    values: dict[str, float] = {}
    neighbours = rules.probe.neighbours
    for source in (R6, R12, R5):
        old, new = read_items(before[source], rules), read_items(after[source], rules)
        if source in rules.update_sources["broken_vectors"]:
            values[f"broken_vectors:{source}"] = float(new.broken)
        if source in rules.update_sources["item_norm"]:
            values[f"item_norm:{source}"] = item_norm(new, probe)
        if source in rules.update_sources["item_cosine"]:
            values[f"item_cosine:{source}"] = mean_cosine(old, new, probe)
        values[f"neighbour_overlap:{source}"] = vector_overlap(old, new, probe, neighbours)
    lists = read_neighbours(before[R4]), read_neighbours(after[R4])
    values[f"neighbour_overlap:{R4}"] = list_overlap(*lists, probe, neighbours)
    return values


# ---------------------------------------------------------------- 2. the distribution


def decile_edges(values: np.ndarray, bins: int) -> tuple[float, ...]:
    """The inner edges of `bins` equal shares of the present values; equal edges count once."""
    present = values[~np.isnan(values)]
    if present.size == 0:
        raise ValueError("no present value to take the edges from")
    quantiles = np.quantile(present.astype(np.float64), np.arange(1, bins) / bins)
    return tuple(float(edge) for edge in np.unique(quantiles))


def histogram(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Counts per bin, then the missing values last: int64 [len(edges) + 2].

    Bin i holds edges[i - 1] < value <= edges[i]; the first and the last bin are open.
    """
    missing = np.isnan(values)
    bins = np.searchsorted(np.asarray(edges, np.float64), values[~missing].astype(np.float64))
    counts = np.bincount(bins, minlength=len(edges) + 1)
    return np.append(counts, np.count_nonzero(missing)).astype(np.int64)


def psi(old: np.ndarray, new: np.ndarray, floor: float) -> float:
    """The PSI of two histograms over their present values (the last count, missing, is left out).

    PSI = sum over the bins of (new_i - old_i) * ln(new_i / old_i), with shares of the present
    values and each share at least `floor`. NaN if a histogram has no present value.
    """
    if old.size != new.size:
        raise ValueError(f"the histograms have {old.size} and {new.size} counts")
    present = old[:-1].astype(np.float64), new[:-1].astype(np.float64)
    if present[0].sum() == 0 or present[1].sum() == 0:
        return float("nan")
    shares = [np.maximum(counts / counts.sum(), floor) for counts in present]
    return float(((shares[1] - shares[0]) * np.log(shares[1] / shares[0])).sum())


def table_histograms(
    parts: Sequence[Path], edges: Mapping[str, Sequence[float]], depth: int | None = None
) -> dict[str, np.ndarray]:
    """Each column's histogram over a table's parts (the rows with depth <= `depth`, if given)."""
    totals = {column: np.zeros(len(edge) + 2, dtype=np.int64) for column, edge in edges.items()}
    for part in parts:
        columns = [*edges] if depth is None else [*edges, DEPTH]
        frame = pl.read_parquet(part, columns=columns)
        if depth is not None:
            frame = frame.filter(pl.col(DEPTH) <= depth)
        for column, edge in edges.items():
            totals[column] += histogram(frame[column].fill_null(float("nan")).to_numpy(), edge)
    return totals


# ---------------------------------------------------------------- 3. the strength


def top_rows(rows: pl.DataFrame, column: str, k: int) -> pl.DataFrame:
    """The first `k` rows of every query in one score's order: query_id, article_idx.

    Stage 3's R6 order (hmrec.preranking.measure.ranked) for any column: the score descending, a
    pair without a score last, ties to the smaller article_idx.
    """
    keyed = rows.select(QUERY_ID, ARTICLE_IDX, pl.col(column).fill_nan(None).alias("__key"))
    ordered = keyed.sort([QUERY_ID, "__key", ARTICLE_IDX], descending=[False, True, False],
                         nulls_last=True)  # fmt: skip
    position = pl.int_range(pl.len()).over(QUERY_ID)
    return ordered.filter(position < k).select(QUERY_ID, ARTICLE_IDX)
