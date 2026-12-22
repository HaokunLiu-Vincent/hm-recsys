"""c3-samples' move of the buyers' rows, timed at full size (v2-s6-m3, part F; docs/mlops_v2.md §7).

A job of its own on a state of its own (configs/v2/tick.yaml, move_timing; scripts/v2_tick.py
--time-move). It runs the tick's own move (hmrec.tick_v2.buyers_view.move_closed_week) on the
shards m2's full-customer T4 tick kept, with the query list of T4's buyers that m2's K tick
committed. That list is a file: no label is read. Both states are read, never written.

    exact   every folder it writes must equal the K tick's, value for value: only rows move
    timed   each folder's seconds and bytes, and the whole move's
    limit   the time limit c3-samples gets: limit_factor x (the move + the samples), rounded up to
            a minute. The samples' seconds come from m2's record (the config names it), because a
            job without labels cannot draw them.
    memory  the process's true peak right after the move, against the memory line of its machine
            type (configs/v2/runtime.yaml): several files are read at once

The table results/move_timing.csv of the timing state is written once, every folder with its
outcome; then a folder that differs stops the job with an error.

This module imports neither torch nor lightgbm.
"""

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.csv_records import read_rows
from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.logging_utils import get_logger
from hmrec.memory import log_process_peak_memory
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.context import other_paths
from hmrec.preranking.settings import load_prerank_settings
from hmrec.r6_search.records import output_record
from hmrec.recall_diagnosis.context import load_v2_process, new_run_id
from hmrec.recall_diagnosis.records import read_week_queries, write_new_table
from hmrec.tick_v2.buyers_view import MovedFolder, buyer_ids, move_closed_week
from hmrec.tick_v2.compare import Outcome, compare_folders
from hmrec.tick_v2.settings import TickSettings, load_tick_settings
from hmrec.tick_v2.shards import SHARD_COLUMNS, shards_table_file

LOGGER = get_logger("tick_v2.move_timing")

TABLE = "move_timing.csv"
WHOLE = "the whole move"
COLUMNS = (
    "folder", "shards", "buyers", "rows", "bytes_read", "seconds", "megabytes_per_second",
    "equal", "measured", "readers", "limit_minutes", "peak_memory_gb", "memory_limit_gb",
)  # fmt: skip


@dataclass(frozen=True)
class MoveTiming:
    """configs/v2/tick.yaml, move_timing.

    Attributes:
        state: The timing's own state ("states/<name>").
        closed: The work state that holds the closed week's shards (read).
        reference: The work state that holds the K tick's buyers' view of that week (read).
        week: The closed week ("T4").
        samples_seconds: What c3-samples took without the move (m2's record).
        limit_factor: The time limit's factor (3: a limit guards against a task that hangs).
    """

    state: str
    closed: str
    reference: str
    week: str
    samples_seconds: float
    limit_factor: float


def read_move_timing(raw: Mapping[str, Any]) -> MoveTiming:
    """The move_timing section of configs/v2/tick.yaml."""
    fields = raw["move_timing"]
    return MoveTiming(
        str(fields["state"]),
        str(fields["closed"]),
        str(fields["reference"]),
        str(fields["week"]),
        float(fields["samples_seconds"]),
        float(fields["limit_factor"]),
    )


def limit_minutes(move_seconds: float, timing: MoveTiming) -> int:
    """The time limit of c3-samples: factor x (the move + the samples), rounded up to a minute."""
    return math.ceil(timing.limit_factor * (move_seconds + timing.samples_seconds) / 60.0)


def folder_row(moved: MovedFolder, outcome: Outcome) -> dict[str, str]:
    """One folder's row of move_timing.csv, from its record and its comparison."""
    record = output_record(moved.folder)
    megabytes = int(record["bytes_read"]) / 1e6
    return {
        "folder": moved.name,
        "shards": str(len(record["moved_from"])),
        "buyers": str(record["buyers"]),
        "rows": str(record["rows"]),
        "bytes_read": str(record["bytes_read"]),
        "seconds": repr(moved.seconds),
        "megabytes_per_second": repr(megabytes / moved.seconds if moved.seconds else 0.0),
        "equal": "yes" if outcome.passed else "no",
        "measured": outcome.measured,
        "readers": str(record["readers"]),
        "limit_minutes": "",
        "peak_memory_gb": "",
        "memory_limit_gb": "",
    }


def whole_row(
    rows: Sequence[Mapping[str, str]], seconds: float, limit: int, memory_gb: tuple[float, float]
) -> dict[str, str]:
    """The last row: the folders' sums, the whole move's seconds, the time limit, the memory.

    Args:
        rows: The folders' rows.
        seconds: The whole move's seconds.
        limit: The time limit it gives c3-samples, in minutes.
        memory_gb: (the process's true peak after the move, its memory line), in GB.
    """
    size = sum(int(row["bytes_read"]) for row in rows)
    return {
        "folder": WHOLE,
        "shards": rows[0]["shards"],
        "buyers": rows[0]["buyers"],
        "rows": str(sum(int(row["rows"]) for row in rows)),
        "bytes_read": str(size),
        "seconds": repr(seconds),
        "megabytes_per_second": repr(size / 1e6 / seconds if seconds else 0.0),
        "equal": "yes" if all(row["equal"] == "yes" for row in rows) else "no",
        "measured": f"{len(rows)} folders",
        "readers": rows[0]["readers"],
        "limit_minutes": str(limit),
        "peak_memory_gb": repr(memory_gb[0]),
        "memory_limit_gb": repr(memory_gb[1]),
    }


def time_move(
    paths: RecallDiagnosisPaths,
    settings: TickSettings,
    timing: MoveTiming,
    run_id: str,
    memory_limit_gb: float,
) -> list[dict[str, str]]:
    """Move the closed week's buyers' rows into the timing state and compare; the table's rows.

    Args:
        paths: The process's paths, on the timing state.
        settings: configs/v2/tick.yaml (the shards' query ids, the readers).
        timing: Its move_timing section.
        run_id: The run's id, for its staging folder.
        memory_limit_gb: The memory line of the process (its machine type's).
    """
    closed, reference = other_paths(paths, timing.closed), other_paths(paths, timing.reference)
    buyers = read_week_queries(reference, timing.week)
    lock = load_recall_lock(paths.recall_lock_file)
    chunk_size = load_prerank_settings(paths.preranking_config_file).query_chunk_size
    ids = buyer_ids(buyers, settings.full.query_id_base[timing.week], chunk_size)
    table = read_rows(shards_table_file(closed.state_root), SHARD_COLUMNS)
    shards = [(row["shard"], int(row["query_id_last"])) for row in table]
    started = time.perf_counter()
    moved = move_closed_week(closed, (paths, run_id), (timing.week, list(lock.quotas)), shards, ids,
                             settings.buyers_view_readers)  # fmt: skip
    seconds = time.perf_counter() - started
    LOGGER.info("the whole move: %d folders in %.1f s", len(moved), seconds)
    # Read before the comparisons below, which hold whole folders and are not part of the move.
    peak = log_process_peak_memory(LOGGER, "the whole move", memory_limit_gb).process_max_rss_gb
    rows = []
    for folder in moved:
        theirs = reference.state_root / folder.folder.relative_to(paths.state_root)
        rows.append(folder_row(folder, compare_folders(folder.folder, theirs, (), 0.0)))
    limit = limit_minutes(seconds, timing)
    return [*rows, whole_row(rows, seconds, limit, (peak, memory_limit_gb))]


def run_move_timing(project: ProjectPaths, environment: Mapping[str, str]) -> int:
    """The timing's job (see the module docstring); 0 if every folder equals the K tick's.

    Raises:
        ValueError: If the process's state is not the timing's.
        RuntimeError: If a folder differs from the K tick's (after the table is written).
    """
    process = load_v2_process(project, environment)
    settings = load_tick_settings(project.tick_config_file)
    timing = read_move_timing(settings.raw)
    root: Path = process.paths.state_root
    if f"{root.parent.name}/{root.name}" != timing.state:
        raise ValueError(f"the timing of the move runs on {timing.state}, not on {root.name}")
    memory_line = process.base.memory.limit_gb
    rows = time_move(process.paths, settings, timing, new_run_id("time-move"), memory_line)
    write_new_table(root / "results" / TABLE, COLUMNS, rows)
    differing = [row["folder"] for row in rows if row["equal"] != "yes"]
    if differing:
        raise RuntimeError(f"the moved folders {differing} differ from the K tick's: stop")
    whole = rows[-1]
    LOGGER.info("every folder equals the K tick's; c3-samples' time limit: %s minutes; peak memory "
                "%s GB of %s", whole["limit_minutes"], whole["peak_memory_gb"],
                whole["memory_limit_gb"])  # fmt: skip
    return 0
