"""The training rows of a search run, read part by part (v2-s3-m1; docs/proposal.md §5.8).

A run that predicts target w trains on the samples of the four weeks before w: m0's samples
(160 negatives per positive in drawn order, so any count up to 160 is a prefix of each query,
hmrec.preranking.samples.nested_mask), or, above 160, a new draw kept in m1's state
(hmrec.preranking.draw). A run at a depth d keeps the sampled rows with depth <= d.

The rows are never concatenated from copies (the memory change m0 proposed, docs/proposal.md
§5.7): read_index makes one pass over the parts for the labels and query ids, and value_parts
yields one part's feature values at a time, which the LightGBM side pushes into its Dataset and
the torch side writes into arrays allocated once. Both give exactly the rows, in the order, of
m0's hmrec.preranking.training_rows.read_training_rows.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.preranking.columns import DEPTH, DRAW, LABEL, POSITIVES, QUERY_ID
from hmrec.preranking.samples import nested_mask
from hmrec.union_search.parts import part_files

FILTER_COLUMNS = [QUERY_ID, LABEL, DRAW, POSITIVES, DEPTH]


def row_filter(negatives: int, depth: int) -> pl.Expr:
    """The sampled rows a run keeps: the nested prefix of `negatives`, at depth <= `depth`."""
    return nested_mask(negatives) & (pl.col(DEPTH) <= depth)


@dataclass(frozen=True)
class TrainingIndex:
    """The training rows of a target: where they are, and their labels and queries.

    Attributes:
        parts: The sample files, in week order then file order.
        part_rows: The kept rows of each file.
        negatives: Negatives per positive kept (the nested prefix).
        depth: The depth kept.
        week_rows: Week -> (first row, end row) of its rows.
        query_ids: int32 [N]; a query's rows are contiguous.
        labels: int8 [N]: 1 for a positive.
    """

    parts: tuple[Path, ...]
    part_rows: tuple[int, ...]
    negatives: int
    depth: int
    week_rows: dict[str, tuple[int, int]]
    query_ids: np.ndarray
    labels: np.ndarray

    @property
    def rows(self) -> int:
        """The training rows."""
        return int(self.labels.size)


def read_index(folders: Mapping[str, Path], negatives: int, depth: int) -> TrainingIndex:
    """One pass over the weeks' sample files (in the given week order) for labels and queries.

    Args:
        folders: Week -> its sample folder (already checked against its record).
        negatives: Negatives per positive to keep.
        depth: The depth to keep.
    """
    keep = row_filter(negatives, depth)
    parts, counts, queries, labels = [], [], [], []
    week_rows: dict[str, tuple[int, int]] = {}
    total = 0
    for week, folder in folders.items():
        first = total
        for part in part_files(folder):
            frame = pl.read_parquet(part, columns=FILTER_COLUMNS).filter(keep)
            parts.append(part)
            counts.append(frame.height)
            queries.append(frame[QUERY_ID].to_numpy().astype(np.int32))
            labels.append(frame[LABEL].to_numpy().astype(np.int8))
            total += frame.height
        week_rows[week] = (first, total)
    return TrainingIndex(tuple(parts), tuple(counts), negatives, depth, week_rows,
                         np.concatenate(queries), np.concatenate(labels))  # fmt: skip


def read_part_values(path: Path, names: Sequence[str], negatives: int, depth: int) -> np.ndarray:
    """float32 [rows, F]: the kept rows' values of the columns `names` (as m0 read them)."""
    columns = list(dict.fromkeys([*FILTER_COLUMNS, *names]))
    frame = pl.read_parquet(path, columns=columns).filter(row_filter(negatives, depth))
    return frame.select(names).cast(pl.Float32).to_numpy()


def value_parts(index: TrainingIndex, names: Sequence[str]) -> Iterator[np.ndarray]:
    """The kept rows' values, one file at a time, in the index's order.

    Raises:
        ValueError: If a file holds another number of kept rows than the index found.
    """
    for path, rows in zip(index.parts, index.part_rows, strict=True):
        values = read_part_values(path, names, index.negatives, index.depth)
        if values.shape[0] != rows:
            raise ValueError(f"{path.name}: {values.shape[0]} rows, the index has {rows}")
        yield values


def longest_query(index: TrainingIndex) -> int:
    """The most rows of one query among the training rows (the sampled list's length)."""
    starts = np.flatnonzero(np.r_[True, index.query_ids[1:] != index.query_ids[:-1]])
    return int(np.diff(np.r_[starts, index.query_ids.size]).max())


def query_sizes(index: TrainingIndex) -> np.ndarray:
    """int32 [G]: the rows of each query, in row order (LightGBM's query groups)."""
    starts = np.flatnonzero(np.r_[True, index.query_ids[1:] != index.query_ids[:-1]])
    return np.diff(np.r_[starts, index.query_ids.size]).astype(np.int32)
