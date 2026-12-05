"""A channel's file of a D week as one part per chunk of queries (v2-s2-m3, the second run).

docs/proposal.md §5.6. The queries of a week, sorted by query_id, are cut into chunks of
query_chunk_size (configs/v2/union_ceiling.yaml); chunk i holds the query rows
[i * size, (i + 1) * size). Every channel's file of the week is a folder with one part per
chunk, part-00000.parquet, ..., so that:

    - a channel is written chunk by chunk and no process holds a whole week of it;
    - a chunk of the union reads one part of each channel (the same queries in each).

AlignedPartWriter takes a channel's batches in ascending query_id (each batch whole queries,
as every channel yields them) and writes each part once all its rows have arrived. A part is
validated (hmrec.recall.base.validate_candidates: columns, dtypes, one row per pair, ranks
1..n in the channel's order, at most `quota` rows) before it is written; a chunk without rows
gets an empty part, so every chunk has its part.

This module imports neither torch nor lightgbm.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.recall.base import ARTICLE_IDX, QUERY_ID, RANK, OutputSpec, validate_candidates
from hmrec.union_search.pairs import ChannelRows, read_channel_rows

PART_PATTERN = "part-{:05d}.parquet"


def part_name(chunk: int) -> str:
    """The file name of a chunk's part, e.g. part-00003.parquet."""
    return PART_PATTERN.format(chunk)


def chunk_count(n_queries: int, chunk_size: int) -> int:
    """The chunks of a week of n_queries queries (at least 1)."""
    if chunk_size <= 0:
        raise ValueError(f"the chunk size must be positive, got {chunk_size}")
    return max(1, -(-n_queries // chunk_size))


def chunk_rows(n_queries: int, chunk_size: int, chunk: int) -> tuple[int, int]:
    """(first, last): the query rows of a chunk, first..last-1."""
    first = chunk * chunk_size
    return first, min(first + chunk_size, n_queries)


@dataclass
class PartStats:
    """What a writer wrote: per part its rows and queries with rows; the deepest list."""

    rows: list[int] = field(default_factory=list)
    queries_with_rows: list[int] = field(default_factory=list)
    max_rows: int = 0

    @property
    def total_rows(self) -> int:
        """Rows of every part."""
        return sum(self.rows)

    @property
    def total_queries_with_rows(self) -> int:
        """Queries with at least one row."""
        return sum(self.queries_with_rows)


class AlignedPartWriter:
    """Writes one channel's batches as one part per chunk of the week's queries.

    Args:
        query_ids: int32 [Q], ascending: every query of the week.
        chunk_size: Queries per chunk.
        folder: The empty folder the parts go to (the run's staging area).
        spec: The channel's output declaration.
        quota: The most rows a query may have (the ceiling).
    """

    def __init__(
        self,
        query_ids: np.ndarray,
        chunk_size: int,
        folder: Path,
        spec: OutputSpec,
        quota: int,
    ) -> None:
        """Prepare the chunks; the folder is created and must not exist."""
        if np.any(np.diff(query_ids) <= 0):
            raise ValueError("the week's query ids must be strictly ascending")
        self.query_ids = query_ids
        self.chunk_size = chunk_size
        self.n_chunks = chunk_count(query_ids.size, chunk_size)
        self.folder = folder
        self.spec = spec
        self.quota = quota
        self.pending: dict[int, list[pl.DataFrame]] = {}
        self.next_chunk = 0
        self.last_query = -1
        self.stats = PartStats()
        folder.mkdir(parents=True, exist_ok=False)

    def chunk_of(self, query_ids: np.ndarray) -> np.ndarray:
        """int64 [n]: the chunk of each query id.

        Raises:
            ValueError: If a query id is not a query of the week.
        """
        rows = np.searchsorted(self.query_ids, query_ids)
        inside = rows < self.query_ids.size
        known = inside & (self.query_ids[np.where(inside, rows, 0)] == query_ids)
        if not known.all():
            raise ValueError(f"{self.spec.channel}: a batch holds queries outside the week")
        return rows // self.chunk_size

    def add(self, batch: pl.DataFrame) -> None:
        """Take one batch (whole queries, after every earlier batch's queries).

        Raises:
            ValueError: If the batch's queries are not after the queries already taken.
        """
        if batch.is_empty():
            return
        batch = batch.sort(QUERY_ID, RANK)
        ids = batch[QUERY_ID].to_numpy()
        if int(ids[0]) <= self.last_query:
            raise ValueError(f"{self.spec.channel}: batches must come in ascending query_id")
        chunks = self.chunk_of(ids)
        starts = np.flatnonzero(np.diff(chunks, prepend=-1))
        bounds = [*starts.tolist(), ids.size]
        for begin, end in zip(bounds[:-1], bounds[1:], strict=True):
            self.pending.setdefault(int(chunks[begin]), []).append(batch.slice(begin, end - begin))
        self.last_query = int(ids[-1])
        # A later batch holds only later queries: every chunk before the last one seen is done.
        self.flush_until(int(chunks[-1]))

    def flush_until(self, chunk: int) -> None:
        """Write every part before `chunk` that is not written yet."""
        while self.next_chunk < chunk:
            self.write_part(self.next_chunk)
            self.next_chunk += 1

    def write_part(self, chunk: int) -> None:
        """Validate and write one chunk's part (empty if no row arrived)."""
        frames = self.pending.pop(chunk, [])
        part = pl.concat(frames) if frames else self.spec.schema.to_frame()
        validate_candidates(part, self.spec, self.quota)
        part.write_parquet(self.folder / part_name(chunk))
        per_query = part.group_by(QUERY_ID).len()
        self.stats.rows.append(part.height)
        self.stats.queries_with_rows.append(per_query.height)
        if per_query.height:
            longest = int(per_query.select(pl.col("len").max()).item())
            self.stats.max_rows = max(self.stats.max_rows, longest)

    def close(self) -> PartStats:
        """Write every part not written yet; returns what was written."""
        self.flush_until(self.n_chunks)
        if self.pending:
            raise ValueError(f"{self.spec.channel}: rows of chunks after the last one")
        return self.stats


def part_files(folder: Path) -> list[Path]:
    """The parts of a channel's folder, in chunk order."""
    return sorted(folder.glob("part-*.parquet"))


def read_part_rows(folder: Path, chunk: int, depth: int, query_ids: np.ndarray) -> ChannelRows:
    """A channel's rows of one chunk with rank <= depth (query_ids: the chunk's queries)."""
    return read_channel_rows(folder / part_name(chunk), depth, query_ids)


PAIR_RANK = [QUERY_ID, ARTICLE_IDX, RANK]
PAIR = [QUERY_ID, ARTICLE_IDX]


@dataclass(frozen=True)
class PrefixCheck:
    """A new file's first `depth` rows against an old file's, summed over chunks.

    Attributes:
        queries_differing: Queries whose (article, rank) rows differ.
        rows_differing: Rows in one file and not the other, (query, article, rank) compared.
        old_rows: The old file's rows within the depth.
        old_rows_kept: Of them, the (query, article) pairs also within the new file's depth,
            whatever their rank.
        query_share_sum: Sum over the queries with old rows of kept / old rows.
        queries_with_old: The queries with old rows.
    """

    queries_differing: int = 0
    rows_differing: int = 0
    old_rows: int = 0
    old_rows_kept: int = 0
    query_share_sum: float = 0.0
    queries_with_old: int = 0

    def __add__(self, other: "PrefixCheck") -> "PrefixCheck":
        """The two checks summed (chunks of one week)."""
        return PrefixCheck(
            self.queries_differing + other.queries_differing,
            self.rows_differing + other.rows_differing,
            self.old_rows + other.old_rows,
            self.old_rows_kept + other.old_rows_kept,
            self.query_share_sum + other.query_share_sum,
            self.queries_with_old + other.queries_with_old,
        )


def prefix_differences(
    part: Path, old_file: Path, depth: int, query_range: tuple[int, int]
) -> PrefixCheck:
    """One chunk's first `depth` rows of a part against the old file (see PrefixCheck).

    Args:
        part: One part of the new file.
        old_file: The old file of the week (sorted by query_id, so the range reads little).
        depth: The old file's depth.
        query_range: The chunk's first and last query id (both inside).
    """
    low, high = query_range
    new = pl.scan_parquet(part).select(PAIR_RANK).filter(pl.col(RANK) <= depth).collect()
    old = (
        pl.scan_parquet(old_file)
        .select(PAIR_RANK)
        .filter(pl.col(QUERY_ID).is_between(low, high) & (pl.col(RANK) <= depth))
        .collect()
    )
    only_new = new.join(old, on=PAIR_RANK, how="anti")
    only_old = old.join(new, on=PAIR_RANK, how="anti")
    differing = pl.concat([only_new, only_old])
    kept = old.join(new.select(PAIR), on=PAIR, how="semi")
    per_query = (
        old.group_by(QUERY_ID).len().rename({"len": "old"})
        .join(kept.group_by(QUERY_ID).len().rename({"len": "kept"}), on=QUERY_ID, how="left")
        .with_columns(pl.col("kept").fill_null(0))
    )  # fmt: skip
    share = float((per_query["kept"] / per_query["old"]).sum()) if per_query.height else 0.0
    return PrefixCheck(
        int(differing[QUERY_ID].n_unique()), differing.height, old.height, kept.height, share,
        per_query.height,
    )  # fmt: skip
