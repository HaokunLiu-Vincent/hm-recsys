"""The records of v2-s6-m3's measurements, in {the job's state}/results/.

    kept_weeks_step_{item}_{step}   one row per finished step of a job: its seconds, its true peak,
                                    the runtime and the commit; written LAST by the step's own
                                    process, so a step with its row is skipped when a job is resumed
    kept_weeks_part_{part}          one row once a part has finished

Every table has one writer and is written in one write, never row by row (AGENTS.md §13).

This module imports neither polars, torch nor lightgbm.
"""

import time
from collections.abc import Callable
from pathlib import Path

from hmrec.csv_records import append_rows
from hmrec.final_test.records import now_utc
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.ranking.context import RankingRun
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

LOGGER = get_logger("kept_weeks.records")

RESULTS = "results"
STEP_TABLE, PART_TABLE = "kept_weeks_step", "kept_weeks_part"
RUN_COLUMNS = (*RUNTIME_COLUMNS, *DEVICE_COLUMNS, "git_commit", "run_id", "finished_at_utc")
STEP_COLUMNS = ("item", "step", "seconds", "process_max_rss_gb", *RUN_COLUMNS)
PART_COLUMNS = ("part", *RUN_COLUMNS)


def results_dir(own: RankingRun) -> Path:
    """{the job's state}/results/."""
    return own.paths.state_root / RESULTS


def step_file(own: RankingRun, item: str, step: str) -> Path:
    """The row of one finished step."""
    return results_dir(own) / f"{STEP_TABLE}_{item}_{step}.csv"


def part_file(own: RankingRun, part: str) -> Path:
    """The row of one finished part."""
    return results_dir(own) / f"{PART_TABLE}_{part}.csv"


def run_columns(own: RankingRun) -> dict[str, str]:
    """The runtime, the commit and the run of this process."""
    return {
        **own.runtime.columns(), **own.runtime.device_columns(),
        "git_commit": own.stamp.git_commit, "run_id": own.run_id, "finished_at_utc": now_utc(),
    }  # fmt: skip


def run_step(own: RankingRun, item: str, step: str, work: Callable[[], None]) -> None:
    """Do a step's work once, then write its row (see the module docstring).

    Raises:
        MemoryError: If the process passed the memory line of its machine; no row is written.
    """
    target = step_file(own, item, step)
    if target.exists():
        LOGGER.info("%s %s: done before", item, step)
        return
    started = time.perf_counter()
    work()
    seconds = time.perf_counter() - started
    peak = read_process_peak_memory().process_max_rss_gb
    if peak > own.runtime.memory_limit_gb:
        raise MemoryError(f"{item} {step}: true peak {peak:.2f} GB is above the memory line "
                          f"{own.runtime.memory_limit_gb} GB; the run stops")  # fmt: skip
    row = {"item": item, "step": step, "seconds": repr(seconds),
           "process_max_rss_gb": repr(peak), **run_columns(own)}  # fmt: skip
    append_rows(target, STEP_COLUMNS, [row])
    LOGGER.info("%s %s: done in %.1f s, true peak %.2f GB", item, step, seconds, peak)


def finish_part(own: RankingRun, part: str) -> None:
    """The part's row, written once, after all its steps."""
    append_rows(part_file(own, part), PART_COLUMNS, [{"part": part, **run_columns(own)}])
    LOGGER.info("part %s: finished", part)


def finished_parts(results: Path) -> set[str]:
    """The parts whose row exists."""
    prefix = f"{PART_TABLE}_"
    return {path.stem[len(prefix) :] for path in results.glob(f"{prefix}*.csv")}
