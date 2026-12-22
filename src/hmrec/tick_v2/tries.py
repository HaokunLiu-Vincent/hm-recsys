"""Tries that were killed: found and recorded by the next run's guard (v2-s6-m3, part B4).

A task that raises writes its own alert line, failed record and row (hmrec.tick_v2.task), and so
does one that the platform asks to stop (hmrec.tick_v2.stop_signal). A task that is killed without
being asked writes nothing: in m2's K tick c3-samples was cancelled after 60 minutes, and the state
held no sign that the try had been made. Every try now writes a start record before its work. guard
runs alone at the start of a run (one run per state), so a start record without an end is a try
that no longer runs. guard then completes the record, for every attempt at the tick's anchor:

    its unit's task.json was written by this try      the try had finished: its row "done"
    its .failed record exists                         the try had failed, or was stopped: its row,
                                                      with the record's own status
    neither                                           the try was killed: a record .failed/<unit>.
                                                      <try>.json with the status "killed", and its
                                                      row "killed" (its seconds are not known)

A try is matched by its key, which is unique, so a record is never written twice. Nothing of the
try's outputs is touched. This module imports only the standard library, hmrec.logging_utils and
the tick's plain modules.
"""

from datetime import date
from typing import Any

from hmrec.logging_utils import get_logger
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.records import (
    DONE,
    FAILED,
    KILLED,
    read_json,
    task_row_file,
    utc_now,
    write_new_json,
    write_task_row,
)

LOGGER = get_logger("tick_v2.tries")

ENDS = (DONE, FAILED, KILLED)
KILLED_DETAIL = "no end record: stopped by the platform; found by the guard of run {run}"


def row_of(start: dict[str, Any], status: str, seconds: str, detail: str) -> dict[str, str]:
    """The try's row of results/tasks/, from its start record."""
    return {
        "anchor": str(start["anchor"]),
        "attempt": str(start["attempt"]),
        "unit": str(start["unit"]),
        "status": status,
        "run": str(start["run"]),
        "seconds": seconds,
        "detail": detail,
        "git_commit": str(start["git_commit"]),
    }


def has_end(state: PipelineState, start: dict[str, Any]) -> bool:
    """True if the try's row of an end (done, failed or killed) exists."""
    key = str(start["try"])
    return any(
        task_row_file(state.results, row_of(start, status, "", ""), key).exists() for status in ENDS
    )


def complete_try(state: PipelineState, anchor: date, start: dict[str, Any], run: str) -> str:
    """Record how a try without an end ended (see the module docstring); its status.

    Args:
        state: The pipeline state.
        anchor: The tick's anchor.
        start: The try's start record.
        run: The run whose guard found it.
    """
    attempt, unit, key = int(start["attempt"]), str(start["unit"]), str(start["try"])
    finished = state.task_file(anchor, attempt, unit)
    failed = state.failed_file(anchor, attempt, unit, key)
    missing = f"its row was missing; written by the guard of run {run}"
    if finished.exists() and read_json(finished)["try"] == key:
        seconds = f"{float(read_json(finished)['seconds']):.1f}"
        write_task_row(state.results, row_of(start, DONE, seconds, missing), key)
        return DONE
    if failed.exists():
        record = read_json(failed)
        # A killed try that an earlier guard recorded has no seconds.
        seconds = f"{float(record['seconds']):.1f}" if "seconds" in record else ""
        status = str(record["status"])
        write_task_row(state.results, row_of(start, status, seconds, missing), key)
        return status
    detail = KILLED_DETAIL.format(run=run)
    write_new_json(
        failed,
        {
            **start,
            "status": KILLED,
            "error": detail,
            "found_by_run": run,
            "found_at_utc": utc_now(),
        },
    )
    write_task_row(state.results, row_of(start, KILLED, "", detail), key)
    return KILLED


def complete_tries(state: PipelineState, anchor: date, run: str) -> list[str]:
    """Every try without an end of every attempt at the anchor, completed.

    Returns:
        "<try key>: <status>" of each try completed, in order ([] when every try had its end).
    """
    completed = []
    for attempt in state.attempts(anchor):
        for path in state.started_files(anchor, attempt):
            start = read_json(path)
            if has_end(state, start):
                continue
            status = complete_try(state, anchor, start, run)
            completed.append(f"{start['try']}: {status}")
            LOGGER.warning("%s a%d: the try %s had no end; recorded as %s",
                           anchor, attempt, start["try"], status)  # fmt: skip
    return completed
