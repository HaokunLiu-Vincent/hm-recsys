"""Read the files of committed folders once each, several at a time, in order (v2-s6-m3, part B1).

Why it exists (docs/mlops_v2.md §7; docs/decisions.md, 2026-12-22, "v2-s6-m3 starts"). In m2's
K tick c3-samples moved T4's buyers' rows out of 79 GB of shard files in 59.6 minutes and passed
its time limit. It read every file twice through the bucket's mount, one file after another: once
to compare its sha256 with its record, once to parse it. The table's 36.27 GB took 28.0 minutes
and the wide table's 29.13 GB 20.8 minutes, about 43 to 47 MB/s over the two readings
(results/v2_s6_m3/move_rates_m2_k.csv); files read from the same mount without parsing, one
after another, came at 101 MB/s (results/v2_s1_m2/local_inputs_s1m2-cpu.csv).

Here a file's bytes are read once, from start to end. The bytes that are hashed are the bytes that
are parsed, so the check is as strict as before. Several files are read, hashed and parsed at the
same time by threads (reading, hashing and Polars' parsing all release Python's lock), and the
results come back in the files' order, so the caller writes the same output as before.

Memory: at most `readers` files are held as bytes and as frames, plus the results that wait for
their turn (at most `readers` too); the caller reduces a frame inside its thread.

This module imports neither torch nor lightgbm.
"""

import hashlib
import io
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from hmrec.r6_search.records import output_record


@dataclass(frozen=True)
class RecordedFile:
    """One file of a committed folder and the sha256 its record names."""

    path: Path
    sha256: str


def recorded_files(folder: Path) -> list[RecordedFile]:
    """The files of a committed folder, in name order, as its record lists them.

    Only the names are compared here; read_checked compares each file's bytes.

    Raises:
        FileNotFoundError: If the folder has no record.
        ValueError: If the folder holds other files than its record names.
    """
    recorded = output_record(folder)["files"]
    present = sorted(path.name for path in folder.iterdir())
    if present != sorted(recorded):
        raise ValueError(f"{folder}: the files differ from their record")
    return [RecordedFile(folder / name, recorded[name]) for name in present]


def read_checked(file: RecordedFile) -> bytes:
    """The file's bytes, read once, after their sha256 was compared with the record.

    Raises:
        ValueError: If the bytes are not the recorded ones.
    """
    content = file.path.read_bytes()
    if hashlib.sha256(content).hexdigest() != file.sha256:
        raise ValueError(
            f"{file.path.parent}: the files differ from their record ({file.path.name})"
        )
    return content


def read_part(file: RecordedFile) -> tuple[pl.DataFrame, int]:
    """(a parquet part parsed from the very bytes that were checked, how many bytes they are)."""
    content = read_checked(file)
    return pl.read_parquet(io.BytesIO(content)), len(content)


def in_order[Item, Result](
    work: Callable[[Item], Result], items: Iterable[Item], readers: int
) -> Iterator[Result]:
    """work(item) for every item, up to `readers` at a time, the results in the items' order.

    An error of one item is raised when its turn comes; the items not started yet are dropped.

    Args:
        work: Called in a thread; it must not depend on the other items.
        items: The items, taken one by one (at most `readers` + 1 are in flight).
        readers: How many threads work at once.

    Raises:
        ValueError: If `readers` is below 1.
    """
    if readers < 1:
        raise ValueError(f"at least one reader, got {readers}")
    pool = ThreadPoolExecutor(max_workers=readers)
    waiting: deque[Future[Result]] = deque()
    try:
        for item in items:
            waiting.append(pool.submit(work, item))
            if len(waiting) > readers:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def read_columns(folder: Path, columns: Sequence[str], readers: int) -> pl.DataFrame:
    """Some columns of a committed folder's parquet parts, in the parts' order, each read once."""

    def part(file: RecordedFile) -> pl.DataFrame:
        return pl.read_parquet(io.BytesIO(read_checked(file)), columns=list(columns))

    return pl.concat(in_order(part, recorded_files(folder), readers))
