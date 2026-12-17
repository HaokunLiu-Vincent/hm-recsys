"""The trial's tasks (docs/mlops_v2.md §17.1; v2-s6-m0).

Each task of the toy pipeline writes a marker into the trial's state and one record per
attempt, then does the one thing it tests:

    cpu, gpu, branch-a, branch-b   a marker (the GPU task's fields: hmrec.pipeline_trial.gpu)
    items                          the loop items without a marker (an output list)
    item                           a marker, after holding its slot for `hold_seconds`
    decide                         "a" when the GPU task and every loop item have a marker, else "b"
    fail                           fails on purpose when the run's parameter says so
    after-failure                  a marker that says what it found: markers and failed records

A unit that has its marker is SKIPPED: the attempt is recorded and nothing else is done
(docs/mlops_v2.md §6.3: the project's state decides what is finished; caching is off).
items and decide only read the state, so they run on every attempt.

Nothing of the system is computed. This module imports only the standard library and
hmrec.pipeline_trial.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from hmrec.pipeline_trial.settings import CHOICE_A, CHOICE_B, TASK_GPU
from hmrec.pipeline_trial.state import (
    commit_marker,
    failed_records,
    has_marker,
    pending_units,
    set_aside_failed,
    write_attempt,
)

STATUS_DONE = "done"
STATUS_SKIPPED = "skipped"
STATUS_FAILED = "failed"
STATUS_READ = "read"  # items and decide: they read the state and output a value


class FailureOnPurpose(RuntimeError):
    """The task `fail` was asked to fail (the run's parameter fail=true)."""


def utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


@dataclass(frozen=True)
class Attempt:
    """One attempt of one unit of the trial.

    Attributes:
        state_root: The trial's state (a v2 state root below scratch/).
        task: The task's name (settings.TASK_NAMES).
        unit: What the marker is named by: the task, or the loop item ("item-1").
        key: The attempt's key: unique per task of a run (the run's task id).
        run_id: The pipeline run's id, as the orchestrator gave it.
        task_id: The pipeline task's id, as the orchestrator gave it.
        fields: The runtime fields of the process (machine type, threads, image digest,
            commit), written into every record and log line.
        now: The clock (a test passes its own).
        sleep: Waits a number of seconds (a test passes its own).
    """

    state_root: Path
    task: str
    unit: str
    key: str
    run_id: str
    task_id: str
    fields: Mapping[str, str]
    now: Callable[[], datetime] = utc_now
    sleep: Callable[[float], None] = time.sleep


@dataclass(frozen=True)
class Outcome:
    """What an attempt did: its status, its output value (if any) and its record's fields."""

    status: str
    output: str | list[str] | None = None
    details: Mapping[str, str | int | bool | list[str]] = field(default_factory=dict)


def base_record(attempt: Attempt, status: str) -> dict[str, str | int | bool | list[str]]:
    """The fields every record of an attempt holds."""
    return {
        "task": attempt.task,
        "unit": attempt.unit,
        "attempt": attempt.key,
        "run_id": attempt.run_id,
        "task_id": attempt.task_id,
        "status": status,
        "at_utc": attempt.now().isoformat(timespec="seconds"),
        **attempt.fields,
    }


def record_attempt(attempt: Attempt, outcome: Outcome) -> Outcome:
    """Write the attempt's record and return the outcome unchanged."""
    record = {**base_record(attempt, outcome.status), **outcome.details}
    if outcome.output is not None:
        record["output"] = outcome.output
    write_attempt(attempt.state_root, attempt.unit, attempt.key, record)
    return outcome


def marker_task(
    attempt: Attempt,
    hold_seconds: float = 0.0,
    details: Mapping[str, str | int | bool | list[str]] | None = None,
) -> Outcome:
    """Skip a unit that has its marker; otherwise hold, then commit its marker.

    Args:
        attempt: The attempt.
        hold_seconds: How long to hold the machine before the marker (a loop item's slot).
        details: More fields for the marker and the attempt's record (the GPU's fields).
    """
    extra = dict(details or {})
    if has_marker(attempt.state_root, attempt.unit):
        return record_attempt(attempt, Outcome(STATUS_SKIPPED, details=extra))
    started = attempt.now()
    if hold_seconds > 0:
        attempt.sleep(hold_seconds)
    extra["started_at_utc"] = started.isoformat(timespec="seconds")
    commit_marker(
        attempt.state_root,
        attempt.unit,
        attempt.key,
        {**base_record(attempt, STATUS_DONE), **extra},
    )
    return record_attempt(attempt, Outcome(STATUS_DONE, details=extra))


def items_task(attempt: Attempt, items: Sequence[str]) -> Outcome:
    """The loop items without a marker, in order (an empty list when all are done)."""
    pending = pending_units(attempt.state_root, items)
    return record_attempt(attempt, Outcome(STATUS_READ, output=pending))


def decide_task(attempt: Attempt, items: Sequence[str]) -> Outcome:
    """Choose a branch: "a" when the GPU task and every loop item have their marker."""
    units = [TASK_GPU, *items]
    finished = all(has_marker(attempt.state_root, unit) for unit in units)
    choice = CHOICE_A if finished else CHOICE_B
    return record_attempt(attempt, Outcome(STATUS_READ, output=choice))


def fail_task(attempt: Attempt, fail: bool) -> Outcome:
    """Fail on purpose when `fail` is True; otherwise a plain marker task.

    A failing attempt writes its staging record and moves it to `.failed/`, records the
    attempt as failed, and raises FailureOnPurpose: the process exits with an error and the
    pipeline task fails.

    Raises:
        FailureOnPurpose: If `fail` is True and the unit has no marker yet.
    """
    if not fail or has_marker(attempt.state_root, attempt.unit):
        return marker_task(attempt)
    record = base_record(attempt, STATUS_FAILED)
    moved = set_aside_failed(attempt.state_root, attempt.unit, attempt.key, record)
    record_attempt(attempt, Outcome(STATUS_FAILED, details={"failed_record": moved.name}))
    raise FailureOnPurpose(f"the task {attempt.unit} fails on purpose (the run's fail=true)")


def after_failure_task(attempt: Attempt, units: Sequence[str]) -> Outcome:
    """A marker that says which units have their marker and what `.failed/` holds."""
    finished = [unit for unit in units if has_marker(attempt.state_root, unit)]
    missing = [unit for unit in units if unit not in finished]
    details: dict[str, str | int | bool | list[str]] = {
        "units_with_marker": finished,
        "units_without_marker": missing,
        "failed_records": failed_records(attempt.state_root),
    }
    return marker_task(attempt, details=details)
