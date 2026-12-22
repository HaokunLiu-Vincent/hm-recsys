"""The buyers' view of a closed full-customer week (docs/mlops_v2.md §7; v2-s6-m2).

To close week W, the close half needs W's training samples, and its evaluation needs W's
predictions, over W's BUYERS. A full-customer tick of W kept every customer's files in shards
(S01 ... S18), whose queries are every customer of a shard with query_id = shard base +
customer_idx. The buyers are known only after W, through stage 6's door. This module MOVES ROWS:
for each folder the close reads, it takes the buyers' rows of every shard, gives each the query id
the buyers mode gives it (the door's query list of W: the week's base plus the buyer's position
among the buyers sorted by customer_idx), and writes them as W's folder in the closing tick's work
state, in the parts the buyers mode cuts a week into (chunk i holds the buyers at positions
[i * size, (i + 1) * size), with an empty part for a chunk without rows). No value is computed:
every row is a shard's row with another query id. The draws of the samples are seeded by
(seed, query_id) (hmrec.ranker.sampling.negative_orders), so with the buyers-mode ids the
samples drawn from this view are the ones the buyers mode draws.

Then the close's buyers-mode code runs on this view unchanged: c3-samples' samples
(hmrec.tick_v2.close_samples) and c2-evaluate's values (hmrec.tick_v2.close). The folders moved:

    search/W/<channel>              the six channels of the recall lock (c3's pre-ranker samples)
    prerank/W/table                 the pre-ranking table at depth 800 (c3's samples, c2's union)
    prerank_search/m0-panels/W      the panel (c2's panel recall)
    ranking/W/wide                  the wide table (c3's ranker samples; the next trainings)
    final_test/top12-<order>/W      each order the release made (c2's MAP@12)

Each shard file is read ONCE, several at a time, and its rows arrive in the files' order
(hmrec.tick_v2.read_once; v2-s6-m3, part B1: in m2's K tick the move read 79 GB twice, one file
after another, and passed the task's time limit). A moved folder's record names what was read and
how long it took, and the task logs one line per folder.

This module imports neither torch nor lightgbm.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hmrec.logging_utils import get_logger
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.steps import PANELS_RUN
from hmrec.ranking.trace import MADE_FROM, SOURCES, merged
from hmrec.tick_v2.read_once import RecordedFile, in_order, read_part, recorded_files
from hmrec.tick_v2.records import bucket_key
from hmrec.union_search.parts import chunk_count, part_name

LOGGER = get_logger("tick_v2.buyers_view")

TABLE, WIDE = "table", "wide"
# The orders o6-dcn writes (stage 5's write_week), and the LightGBM order o5-shard writes into a
# folder of its own (a degraded release serves it).
TOP12_ORDERS = ("blend", "lightgbm", "dcnv2", "prerank", "rrf", "lightgbm-alone")
WeekFolder = Callable[[RecallDiagnosisPaths, str], Path]
Shards = Sequence[tuple[str, int]]


@dataclass(frozen=True)
class BuyerIds:
    """How a buyer's rows move: from the shard's query id to the buyers-mode one.

    Attributes:
        shard_ids: int64 [n], the buyers' query ids in the shards (shard base + customer_idx),
            ascending.
        buyer_ids: int64 [n], their buyers-mode query ids, in the same order (ascending too).
        chunk_size: The queries of one part in the buyers mode.
    """

    shard_ids: np.ndarray
    buyer_ids: np.ndarray
    chunk_size: int

    @property
    def chunks(self) -> int:
        """The parts of the buyers' week."""
        return chunk_count(int(self.buyer_ids.size), self.chunk_size)

    def chunk_of(self, buyer_ids: np.ndarray) -> np.ndarray:
        """The part of each buyers-mode query id (its position // chunk_size), int64."""
        return (buyer_ids - int(self.buyer_ids[0])) // self.chunk_size


def buyer_ids(buyers: pl.DataFrame, shard_base: int, chunk_size: int) -> BuyerIds:
    """The move of every buyer of the closed week.

    Args:
        buyers: The door's query list of the week: query_id, customer_idx (one row per buyer).
        shard_base: The query_id of customer_idx 0 in the week's shards.
        chunk_size: The queries of one part in the buyers mode.

    Raises:
        ValueError: If the buyers' query ids are not consecutive in customer_idx order (the
            buyers mode numbers a week's queries by their position).
    """
    ordered = buyers.sort("customer_idx")
    new = ordered[QUERY_ID].to_numpy().astype(np.int64)
    if new.size and not np.array_equal(new, new[0] + np.arange(new.size, dtype=np.int64)):
        raise ValueError("the buyers' query ids are not their positions in customer_idx order")
    old = shard_base + ordered["customer_idx"].to_numpy().astype(np.int64)
    return BuyerIds(old, new, chunk_size)


@dataclass(frozen=True)
class ShardFolder:
    """One shard's committed folder to move from.

    Attributes:
        folder: The folder (in the closed week's work state).
        last_query_id: The shard's last query id (shard base + its last customer_idx).
        key: Its key below the bucket, for the record.
    """

    folder: Path
    last_query_id: int
    key: str


def moved_rows(frame: pl.DataFrame, ids: BuyerIds) -> pl.DataFrame:
    """A shard part's rows of buyers, with their buyers-mode query ids (the dtype kept)."""
    query_ids = frame[QUERY_ID].to_numpy().astype(np.int64)
    found = np.searchsorted(ids.shard_ids, query_ids)
    inside = found < ids.shard_ids.size
    keep = np.zeros(query_ids.size, dtype=bool)
    keep[inside] = ids.shard_ids[found[inside]] == query_ids[inside]
    kept = frame.filter(pl.Series(keep))
    new = pl.Series(QUERY_ID, ids.buyer_ids[found[keep]]).cast(frame.schema[QUERY_ID])
    return kept.with_columns(new)


@dataclass
class ChunkWriter:
    """Writes the buyers' parts in order: a part once all its rows have arrived.

    Attributes:
        staging: The staging folder of the moved output.
        ids: The buyers' move.
        schema: The parts' schema (for a part without rows).
        pending: Rows of parts not written yet, by part.
        written: The next part to write.
        rows: Rows written so far.
    """

    staging: Path
    ids: BuyerIds
    schema: pl.Schema | None = None
    pending: dict[int, list[pl.DataFrame]] | None = None
    written: int = 0
    rows: int = 0

    def add(self, frame: pl.DataFrame) -> None:
        """Rows of one shard part (already moved), in ascending query id."""
        if self.schema is None:
            self.schema = frame.schema
        if self.pending is None:
            self.pending = {}
        if frame.height == 0:
            return
        chunks = self.ids.chunk_of(frame[QUERY_ID].to_numpy().astype(np.int64))
        for chunk in np.unique(chunks):
            piece = frame.filter(pl.Series(chunks == chunk))
            self.pending.setdefault(int(chunk), []).append(piece)

    def flush_below(self, chunk_end: int) -> None:
        """Write every part before `chunk_end` (all their rows have arrived)."""
        while self.written < min(chunk_end, self.ids.chunks):
            self.write_part(self.written)
            self.written += 1

    def write_part(self, chunk: int) -> None:
        """One part: its rows in order, or an empty part with the schema."""
        pieces = (self.pending or {}).pop(chunk, [])
        if self.schema is None:
            raise ValueError("no source part was read: the parts' schema is unknown")
        frame = pl.concat(pieces) if pieces else pl.DataFrame(schema=self.schema)
        frame.write_parquet(self.staging / part_name(chunk))
        self.rows += frame.height


def complete_chunks(ids: BuyerIds, last_shard_id: int) -> int:
    """The parts whose every buyer lies in a shard read so far (query ids up to last_shard_id)."""
    seen = int(np.searchsorted(ids.shard_ids, last_shard_id, side="right"))
    if seen >= ids.shard_ids.size:
        return ids.chunks
    return seen // ids.chunk_size


def write_buyers_parts(
    sources: Sequence[ShardFolder], staging: Path, ids: BuyerIds, readers: int
) -> tuple[int, int]:
    """The buyers' parts of every shard's folder, written into `staging`; (rows, bytes read).

    Every shard file is read once, `readers` at a time; a thread keeps only the buyers' rows of
    its file, and the rows reach the writer in the files' order (hmrec.tick_v2.read_once).

    Raises:
        ValueError: If a source differs from its record, or no source has a part.
    """
    listed = in_order(lambda source: recorded_files(source.folder), sources, readers)
    parts = [(source, file) for source, files in zip(sources, listed, strict=True)
             for file in files]  # fmt: skip

    def buyers_rows(part: tuple[ShardFolder, RecordedFile]) -> tuple[pl.DataFrame, int]:
        frame, size = read_part(part[1])
        return moved_rows(frame, ids), size  # the shard's other rows are dropped in the thread

    writer = ChunkWriter(staging, ids)
    bytes_read, previous = 0, None
    for (source, _), (rows, size) in zip(parts, in_order(buyers_rows, parts, readers), strict=True):
        if previous is not None and source is not previous:
            # Every part of the shard before this one has arrived.
            writer.flush_below(complete_chunks(ids, previous.last_query_id))
        writer.add(rows)
        bytes_read += size
        previous = source
    writer.flush_below(ids.chunks)
    return writer.rows, bytes_read


def move_folder(
    sources: Sequence[ShardFolder],
    target: Path,
    staging: Path,
    ids: BuyerIds,
    readers: int,
    week: str = "",
) -> dict[str, Any]:
    """Move the buyers' rows of every shard's folder into the week's folder (see the docstring).

    Args:
        sources: Each shard's committed folder, in shard order.
        target: The week's folder in the closing tick's work state; it must not exist.
        staging: A new staging folder of the run.
        ids: The buyers' move.
        readers: How many shard files are read at once (configs/v2/tick.yaml, buyers_view).
        week: The closed week: the record's week fields name it, not the first shard.

    Returns:
        The target's record.

    Raises:
        ValueError: If a source differs from its record, no source has a part, or the shards'
            tables were computed from different models.
    """
    if not sources:
        raise ValueError(f"{target.name}: no shard folder to move from")
    started = time.perf_counter()
    rows, bytes_read = write_buyers_parts(sources, staging, ids, readers)
    read_seconds = time.perf_counter() - started
    records = [output_record(source.folder) for source in sources]
    dropped = ("files", "run_id", "shard", MADE_FROM)
    kept = {key: value for key, value in records[0].items() if key not in dropped}
    for key in ("fold", "week", "target"):
        if key in kept and week:
            kept[key] = week
    if any(SOURCES in record for record in records):
        kept[SOURCES] = merged(records)  # every shard names the same checkpoints and R5 fit
    fields = {
        **kept,
        "moved_from": [source.key for source in sources],
        "buyers": int(ids.buyer_ids.size),
        "rows": rows,
        "how": "the buyers' rows of every shard, with their buyers-mode query ids; no value "
        "computed (docs/mlops_v2.md §7)",
        "bytes_read": bytes_read,
        "read_seconds": read_seconds,
        "readers": readers,
    }
    record = commit_folder(staging, target, fields)
    LOGGER.info(
        "moved %s/%s: %d shards, %d rows of %d buyers; %.2f GB read once in %.1f s, committed "
        "after %.1f s",
        target.parent.name, target.name, len(sources), rows, ids.buyer_ids.size,
        bytes_read / 1e9, read_seconds, time.perf_counter() - started,
    )  # fmt: skip
    return record


# ---------------------------------------------------------------- the closed week's folders


def shard_folders(paths: RecallDiagnosisPaths, week_folder: WeekFolder, shards: Shards) -> list[
    ShardFolder
]:  # fmt: skip
    """One kind of folder of every shard of the closed week, in shard order."""
    bucket_root = paths.state_root.parent.parent
    folders = []
    for shard, last_query_id in shards:
        folder = week_folder(paths, shard)
        folders.append(ShardFolder(folder, last_query_id, bucket_key(folder, bucket_root)))
    return folders


def closed_week_folders(
    channels: Sequence[str], paths: RecallDiagnosisPaths, shards: Sequence[str]
) -> dict[str, WeekFolder]:
    """The kinds of folder the close reads (see the module docstring), by a name of their own.

    The Top-12 folders are the orders the release made for every customer: those EVERY shard holds.
    A degraded release made the LightGBM order everywhere (in a folder of its own); its other
    orders may be there for some shards only, if o6-dcn failed in the others, and are not moved.
    """
    kinds: dict[str, WeekFolder] = {
        f"channel-{channel}": channel_folder(channel) for channel in channels
    }
    kinds["table"] = lambda paths, week: paths.prerank_output_dir(week, TABLE)
    kinds["panel"] = lambda paths, week: paths.prerank_search_dir(PANELS_RUN, week)
    kinds["wide"] = lambda paths, week: paths.ranking_output_dir(week, WIDE)
    for order in TOP12_ORDERS:
        folders = [paths.final_test_dir(f"top12-{order}", shard) for shard in shards]
        if all(RecallDiagnosisPaths.r6_record_file(folder).exists() for folder in folders):
            kinds[f"top12-{order}"] = top12_folder(order)
    return kinds


def channel_folder(channel: str) -> WeekFolder:
    """search/<week>/<channel>."""
    return lambda paths, week: paths.search_week_dir(week) / channel


def top12_folder(order: str) -> WeekFolder:
    """final_test/top12-<order>/<week>."""
    return lambda paths, week: paths.final_test_dir(f"top12-{order}", week)


@dataclass(frozen=True)
class MovedFolder:
    """One folder of the buyers' view: its name, where it lies, and how long it took.

    Attributes:
        name: The kind of folder ("table", "channel-r1_popularity", "top12-blend").
        folder: The week's committed folder in the closing tick's work state.
        seconds: Reading, writing and committing it; 0.0 if an earlier try had committed it.
    """

    name: str
    folder: Path
    seconds: float


def move_closed_week(
    closed: RecallDiagnosisPaths,
    own: tuple[RecallDiagnosisPaths, str],
    week_and_channels: tuple[str, Sequence[str]],
    shards: Shards,
    ids: BuyerIds,
    readers: int,
) -> list[MovedFolder]:
    """Every folder of the buyers' view of the closed week, moved once (skipped if committed).

    Args:
        closed: The closed week's work state (the previous release's), which holds the shards.
        own: (the closing tick's work state, its run id).
        week_and_channels: (the closed week, the recall lock's channel folders).
        shards: (shard, last query id) of the closed week, in order.
        ids: The buyers' move.
        readers: How many shard files are read at once.

    Returns:
        The week's folders in the closing tick's work state.
    """
    paths, run_id = own
    week, channels = week_and_channels
    moved = []
    names = [shard for shard, _ in shards]
    for name, week_folder in closed_week_folders(channels, closed, names).items():
        target = week_folder(paths, week)
        started, seconds = time.perf_counter(), 0.0
        if not output_is_done(target):
            staging = paths.final_test_staging_dir(run_id) / f"buyers-{name}"
            staging.mkdir(parents=True, exist_ok=False)
            sources = shard_folders(closed, week_folder, shards)
            move_folder(sources, target, staging, ids, readers, week)
            seconds = time.perf_counter() - started
        else:
            LOGGER.info("%s of %s was moved before: not moved again", name, week)
        moved.append(MovedFolder(name, verified_folder(target), seconds))
    return moved
