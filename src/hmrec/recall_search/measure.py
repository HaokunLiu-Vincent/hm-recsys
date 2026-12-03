"""Per-label and per-query measurements of one D week for the recall search (v2-s2-m0).

docs/proposal.md §5.3; the statistic of docs/decisions.md 2026-12-03, decision 5. The base
union is the six v1 channels at the reference quotas (their frozen files of v2-s1-m1);
for a configuration of R6 it is the other five. A label (query_id, article_idx) is "base
hit" if the base union holds it. For every file the measurement keeps, per label, its rank
in the file (0: not there), and per query the rows of the file and the rows not in the base
union. Every quota of a ladder is a rank prefix of the file, so

    added hits of query q at quota k = labels of q with no base hit and 0 < rank <= k,
    alone hits of query q at quota k = labels of q with 0 < rank <= k.

The files are read in chunks of whole queries (they are sorted by query_id), only the
columns query_id, article_idx and rank. A pair is one int64 key: query_id << 32 | article_idx.

This module reads no label itself: the label pairs are passed in. It imports neither torch
nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

QUERY_ID = "query_id"
ARTICLE_IDX = "article_idx"
RANK = "rank"
PAIR = [QUERY_ID, ARTICLE_IDX]


@dataclass(frozen=True)
class WeekLabels:
    """The answers of one week, as arrays.

    Attributes:
        query_ids: int32 [n_q], ascending: every query of the week.
        label_query: int32 [n_l]: the query of each label, ascending (labels sorted by pair).
        label_keys: int64 [n_l]: the pair key of each label, ascending.
        label_rows: int64 [n_l]: the row of each label's query in query_ids.
        new_article: bool [n_l]: the article's first sale is in [a - 28, a).
        no_history: bool [n_q]: the customer bought nothing before the anchor.
    """

    query_ids: np.ndarray
    label_query: np.ndarray
    label_keys: np.ndarray
    label_rows: np.ndarray
    new_article: np.ndarray
    no_history: np.ndarray

    @property
    def labels_per_query(self) -> np.ndarray:
        """int64 [n_q]: the labels of each query (at least 1 for a query of a D week)."""
        return np.bincount(self.label_rows, minlength=len(self.query_ids))


@dataclass(frozen=True)
class FileMeasures:
    """What one file gives on one week.

    Attributes:
        label_rank: int32 [n_l]: the label's rank in the file, 0 if absent.
        rows_per_query: int32 [n_q]: rows of the file (its maximum cutoff).
        unique_per_query: int32 [n_q]: rows not in the base union.
    """

    label_rank: np.ndarray
    rows_per_query: np.ndarray
    unique_per_query: np.ndarray


def pair_keys(query_ids: np.ndarray, articles: np.ndarray) -> np.ndarray:
    """int64 keys query_id << 32 | article_idx (both non-negative int32)."""
    return (query_ids.astype(np.int64) << 32) | articles.astype(np.int64)


def week_labels(
    queries: pl.DataFrame,
    labels: pl.DataFrame,
    article_slices: pl.DataFrame,
    user_slices: pl.DataFrame,
) -> WeekLabels:
    """The answers of one week as arrays.

    Args:
        queries: One row per query; query_id.
        labels: One row per label pair; query_id, article_idx.
        article_slices: One row per label pair with article_slice (hmrec.eval.slices).
        user_slices: One row per query with user_slice (hmrec.eval.slices).

    Raises:
        ValueError: If a label's query is not a query of the week.
    """
    query_ids = np.sort(queries[QUERY_ID].to_numpy().astype(np.int32))
    pairs = labels.select(PAIR).unique().sort(PAIR)
    flags = pairs.join(article_slices, on=PAIR, how="left", maintain_order="left")
    label_query = pairs[QUERY_ID].to_numpy().astype(np.int32)
    rows = np.searchsorted(query_ids, label_query)
    known = rows < len(query_ids)
    if not known.all() or (query_ids[rows[known]] != label_query[known]).any():
        raise ValueError("a label's query is not a query of the week")
    users = queries.select(QUERY_ID).join(user_slices, on=QUERY_ID, how="left").sort(QUERY_ID)
    return WeekLabels(
        query_ids=query_ids,
        label_query=label_query,
        label_keys=pair_keys(label_query, pairs[ARTICLE_IDX].to_numpy()),
        label_rows=rows.astype(np.int64),
        new_article=(flags["article_slice"] == "new_article").to_numpy(),
        no_history=(users["user_slice"] == "no_history").to_numpy(),
    )


def read_rows(path: Path, low: int, high: int, quota: int | None) -> pl.DataFrame:
    """The rows of queries low <= query_id <= high with rank <= quota (None: all)."""
    scan = pl.scan_parquet(path).select(QUERY_ID, ARTICLE_IDX, RANK)
    scan = scan.filter(pl.col(QUERY_ID).is_between(low, high))
    if quota is not None:
        scan = scan.filter(pl.col(RANK) <= quota)
    return scan.collect()


def chunk_keys(
    files: Mapping[str, Path], quotas: Mapping[str, int], low: int, high: int
) -> np.ndarray:
    """The sorted distinct pair keys of the union of the files at their quotas, for a chunk."""
    parts = [np.zeros(0, dtype=np.int64)]
    for name, path in files.items():
        rows = read_rows(path, low, high, quotas[name])
        parts.append(pair_keys(rows[QUERY_ID].to_numpy(), rows[ARTICLE_IDX].to_numpy()))
    return np.unique(np.concatenate(parts))


def contained(sorted_reference: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Whether each key is in the sorted reference: bool [len(keys)]."""
    if sorted_reference.size == 0:
        return np.zeros(len(keys), dtype=bool)
    position = np.searchsorted(sorted_reference, keys)
    inside = position < sorted_reference.size
    safe = np.where(inside, position, 0)
    return inside & (sorted_reference[safe] == keys)


def label_ranks(rows: pl.DataFrame, wanted: np.ndarray) -> np.ndarray:
    """int32 [len(wanted)]: the rank of each wanted pair key in `rows` (0: absent)."""
    keys = pair_keys(rows[QUERY_ID].to_numpy(), rows[ARTICLE_IDX].to_numpy())
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_ranks = rows[RANK].to_numpy()[order]
    found = contained(sorted_keys, wanted)
    position = np.searchsorted(sorted_keys, wanted)
    safe = np.where(found, position, 0)
    if sorted_ranks.size == 0:
        return np.zeros(len(wanted), dtype=np.int32)
    return np.where(found, sorted_ranks[safe], 0).astype(np.int32)


@dataclass
class WeekMeasures:
    """Everything one week gives: the labels, the two base unions and every file.

    Attributes:
        labels: The week's answers.
        base_hit: bool [n_l]: the six v1 channels at the reference quotas hold the label.
        base5_hit: bool [n_l]: the same without R6 (the base of R6's configurations).
        files: name -> its measures.
    """

    labels: WeekLabels
    base_hit: np.ndarray
    base5_hit: np.ndarray
    files: dict[str, FileMeasures]


def empty_measures(labels: WeekLabels, names: list[str]) -> WeekMeasures:
    """Zero arrays of the right shapes for every file."""
    n_q, n_l = len(labels.query_ids), len(labels.label_keys)
    files = {
        name: FileMeasures(
            np.zeros(n_l, dtype=np.int32),
            np.zeros(n_q, dtype=np.int32),
            np.zeros(n_q, dtype=np.int32),
        )
        for name in names
    }
    return WeekMeasures(labels, np.zeros(n_l, dtype=bool), np.zeros(n_l, dtype=bool), files)


def add_file_chunk(
    measures: FileMeasures,
    rows: pl.DataFrame,
    reference: np.ndarray,
    labels: WeekLabels,
    label_part: slice,
) -> None:
    """Add one chunk of a file: its label ranks, its rows and its rows outside the base."""
    measures.label_rank[label_part] = label_ranks(rows, labels.label_keys[label_part])
    query_rows = np.searchsorted(labels.query_ids, rows[QUERY_ID].to_numpy())
    n_q = len(labels.query_ids)
    measures.rows_per_query[:] += np.bincount(query_rows, minlength=n_q).astype(np.int32)
    keys = pair_keys(rows[QUERY_ID].to_numpy(), rows[ARTICLE_IDX].to_numpy())
    outside = ~contained(reference, keys)
    unique = np.bincount(query_rows[outside], minlength=n_q).astype(np.int32)
    measures.unique_per_query[:] += unique


def measure_week(
    labels: WeekLabels,
    base_files: Mapping[str, Path],
    base_quotas: Mapping[str, int],
    files: Mapping[str, Path],
    r6_channel: str,
    r6_names: set[str],
    chunk_size: int,
) -> WeekMeasures:
    """Measure every file of one week against the base unions, in chunks of whole queries.

    Args:
        labels: The week's answers.
        base_files: The six v1 channels' frozen files.
        base_quotas: Their reference quotas.
        files: name -> a file to measure (whole; its maximum cutoff).
        r6_channel: The name of R6 among the base files.
        r6_names: The files measured against the five channels without R6.
        chunk_size: Queries per chunk.
    """
    measures = empty_measures(labels, list(files))
    five = {name: path for name, path in base_files.items() if name != r6_channel}
    for start in range(0, len(labels.query_ids), chunk_size):
        end = min(start + chunk_size, len(labels.query_ids))
        low, high = int(labels.query_ids[start]), int(labels.query_ids[end - 1])
        label_part = slice(
            int(np.searchsorted(labels.label_rows, start)),
            int(np.searchsorted(labels.label_rows, end)),
        )
        keys5 = chunk_keys(five, base_quotas, low, high)
        keys_r6 = chunk_keys({r6_channel: base_files[r6_channel]}, base_quotas, low, high)
        keys6 = np.union1d(keys5, keys_r6)
        wanted = labels.label_keys[label_part]
        measures.base5_hit[label_part] = contained(keys5, wanted)
        measures.base_hit[label_part] = contained(keys6, wanted)
        for name, path in files.items():
            reference = keys5 if name in r6_names else keys6
            rows = read_rows(path, low, high, None)
            add_file_chunk(measures.files[name], rows, reference, labels, label_part)
    return measures
