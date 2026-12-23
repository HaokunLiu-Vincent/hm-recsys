"""One unit of a tick: skip it if it is finished, run it, record it last (docs/mlops_v2.md §6.3).

A unit is a task, or a shard's task ("o5-shard-t4"). The project's state decides what is finished:

    finished    its record weeks/<anchor>/a<n>/<unit>/task.json exists: the unit starts, records
                "skipped" in a row of its own (results/tasks/) and ends, so a rerun never
                computes it again. A chain's task first checks that its checkpoint names the week it
                should (hmrec.tick_v2.chain_weeks, v2-s6-m5); if it does not, the try fails like any
                other, and the record task.json stays
    a run       the try's start record is written (.started/<unit>.<try>.json), then the unit's work
                runs; its record is written LAST, once, naming the attempt, the commit, the two
                image digests, the machine, the seconds and every file it committed (by key below
                the bucket, with sha256)
    a failure   a try that raised writes one structured line step_failed (hmrec.structured_logs),
                .failed/<unit>.<try>.json (the error's type and message) and its row, and raises:
                the custom job fails and the run ends FAILED. The unit's committed outputs stay;
                the next run of the attempt finds them committed (stage 5's code skips a committed
                output)
    a kill      a try the platform stops (its time limit, its run cancelled) writes the same three,
                with the status "killed", if the platform asks before it kills
                (hmrec.tick_v2.stop_signal). If it does not, the try writes nothing more: its start
                record has no end, and the next run's guard records it as killed
                (hmrec.tick_v2.tries; v2-s6-m3)

The line comes first and is flushed, in both cases: it needs only the process's output, and a try
that is being stopped may have no time for the rest.

Every try logs a line when it starts and one when it ends. Until v2-s6-m3 it logged none, and a task
whose own steps log nothing left no line of the project in Cloud Logging (c3-samples of m2's K tick;
docs/decisions.md, 2026-12-22, "v2-s6-m3 starts").

A failure injected on purpose (configs/v2/tick.yaml, failure_injection; m1's step 3): the run
parameter fail_task "<task>:<step>" makes that task raise right after that step. It is refused in
any state but the ones the config allows.

This module imports only the standard library, hmrec.logging_utils, hmrec.structured_logs and the
tick's plain modules.
"""

import re
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.logging_utils import get_logger
from hmrec.structured_logs import STEP_FAILED, emit_alert
from hmrec.tick_v2.guard import RunIdentity, TickPlan
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.records import (
    DONE,
    FAILED,
    KILLED,
    SKIPPED,
    FileEntry,
    utc_now,
    write_new_json,
    write_task_row,
)
from hmrec.tick_v2.stop_signal import StopWatch

LOGGER = get_logger("tick_v2.task")

STOPPED = "the platform stopped it (SIGTERM): its time limit, or its run was cancelled"

# A resolved task id: Vertex AI gives {{$.pipeline_task_uuid}} as a signed 64-bit integer (the
# trial, docs/mlops_v2.md §17.4); a negative one keeps its digits after "n" (job_once's key
# starts with a letter or a digit).
RESOLVED_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,99}$")
NEGATIVE_ID = re.compile(r"^-[0-9]{1,19}$")


class InjectedFailure(RuntimeError):
    """A failure injected on purpose (m1's step 3), only in a state that allows it."""


@dataclass(frozen=True)
class UnitContext:
    """What one unit of a tick knows.

    Attributes:
        state: The pipeline state.
        plan: guard's plan of the tick.
        identity: The run, the commit, the two image digests.
        unit: The unit's name ("c1-ingest", "o5-shard-t4").
        try_key: The try's key (from the task's id).
        runtime: The machine type and the thread count of this process (for the record).
        fail_task: The injected failure ("<task>:<step>"), or "".
    """

    state: PipelineState
    plan: TickPlan
    identity: RunIdentity
    unit: str
    try_key: str
    runtime: Mapping[str, str]
    fail_task: str


def try_key(unit: str, task_id: str) -> str:
    """The key of one try of a unit: "<unit>-<task id>" ("n" for a negative id), or random."""
    if NEGATIVE_ID.fullmatch(task_id):
        return f"{unit}-n{task_id[1:]}"
    if RESOLVED_ID.fullmatch(task_id):
        return f"{unit}-{task_id}"
    return f"{unit}-unresolved-{secrets.token_hex(4)}"


def check_injection(fail_task: str, state_name: str, allowed: tuple[str, ...]) -> None:
    """A failure may be injected only in a state the config allows, as "<task>:<step>".

    Raises:
        ValueError: Otherwise.
    """
    if not fail_task:
        return
    if state_name not in allowed:
        raise ValueError(f"a failure is injected only in {list(allowed)}, not in {state_name}")
    if fail_task.count(":") != 1:
        raise ValueError(f"fail_task is '<task>:<step>', got {fail_task!r}")


def inject_after(context: UnitContext, task: str, step: str) -> None:
    """Raise InjectedFailure if the run asked this task, or this unit, to fail after this step.

    "<task>:<step>" fails the task in every shard; "<unit>:<step>" (e.g. "o5-shard-s03:week",
    v2-s6-m2) fails one shard's task only, while the loop's other items go on.
    """
    if context.fail_task in (f"{task}:{step}", f"{context.unit}:{step}"):
        raise InjectedFailure(f"{context.unit} fails on purpose after {step} (the run's fail_task)")


def record_fields(context: UnitContext) -> dict[str, Any]:
    """What every record of the unit says about the tick and the code."""
    plan = context.plan
    return {
        "unit": context.unit,
        "anchor": plan.anchor.isoformat() if plan.anchor else "",
        "week": plan.week,
        "attempt": plan.attempt,
        "work_state": plan.work_state,
        "run": context.identity.run,
        "try": context.try_key,
        "git_commit": context.identity.git_commit,
        "pipeline_digest": context.identity.pipeline_digest,
        "gpu_digest": context.identity.gpu_digest,
        **context.runtime,
    }


def task_row(context: UnitContext, status: str, seconds: float, detail: str) -> dict[str, str]:
    """A row of results/tasks.csv."""
    plan = context.plan
    return {
        "anchor": plan.anchor.isoformat() if plan.anchor else "",
        "attempt": str(plan.attempt),
        "unit": context.unit,
        "status": status,
        "run": context.identity.run,
        "seconds": f"{seconds:.1f}",
        "detail": detail,
        "git_commit": context.identity.git_commit,
    }


def unit_label(context: UnitContext) -> str:
    """The unit in a log line: "c3-samples of 2020-09-23 a1"."""
    plan = context.plan
    anchor = plan.anchor.isoformat() if plan.anchor else "no tick"
    return f"{context.unit} of {anchor} a{plan.attempt}"


def write_start(context: UnitContext) -> None:
    """The try's start record, written once, before its work (see "a kill" above)."""
    plan = context.plan
    if plan.anchor is None:
        raise ValueError("a unit runs only inside a tick (guard found nothing to do)")
    write_new_json(
        context.state.started_file(plan.anchor, plan.attempt, context.unit, context.try_key),
        {**record_fields(context), "started_at_utc": utc_now()},
    )


def check_before_skip(
    context: UnitContext, recheck: Callable[[], None], clock: Callable[[], float]
) -> None:
    """What a unit that was finished before still checks (see run_unit).

    Raises:
        Exception: Whatever the check raised, after the try's failed record and its alert line.
    """
    started = clock()
    try:
        recheck()
    except Exception as error:
        failed_record(context, error, clock() - started)
        raise


def run_unit(
    context: UnitContext,
    work: Callable[[], tuple[list[FileEntry], dict[str, Any]]],
    clock: Callable[[], float],
    recheck: Callable[[], None] | None = None,
) -> str:
    """Run the unit once (see the module docstring); its status.

    Args:
        context: The unit.
        work: Runs the unit's work; returns the files it committed and its facts.
        clock: A monotonic clock in seconds (time.perf_counter).
        recheck: What the unit still checks when it was finished before, or None. It raises to
            stop the tick.

    Raises:
        Exception: Whatever the work or the recheck raised, after its failed record and its alert
            line.
    """
    plan = context.plan
    if plan.anchor is None:
        raise ValueError("a unit runs only inside a tick (guard found nothing to do)")
    record_file = context.state.task_file(plan.anchor, plan.attempt, context.unit)
    if record_file.exists():
        if recheck is not None:
            check_before_skip(context, recheck, clock)
        write_task_row(
            context.state.results,
            task_row(context, SKIPPED, 0.0, "finished before"),
            context.try_key,
        )
        LOGGER.info("%s was finished before: nothing runs", unit_label(context))
        return SKIPPED
    write_start(context)
    LOGGER.info("%s starts (run %s, try %s)", unit_label(context), context.identity.run,
                context.try_key)  # fmt: skip
    started = clock()
    with StopWatch(lambda: stopped_record(context, clock() - started)) as watch:
        try:
            files, facts = work()
        except Exception as error:
            watch.disarm()
            failed_record(context, error, clock() - started)
            raise
        # The work is done: from here on a stop must not record this try as killed.
        watch.disarm()
    seconds = clock() - started
    write_new_json(
        record_file,
        {
            **record_fields(context),
            **facts,
            "status": DONE,
            "seconds": seconds,
            "files": [entry.plain() for entry in files],
            "finished_at_utc": utc_now(),
        },
    )
    write_task_row(context.state.results, task_row(context, DONE, seconds, ""), context.try_key)
    LOGGER.info("%s done in %.1f s: %d files recorded", unit_label(context), seconds, len(files))
    return DONE


@dataclass(frozen=True)
class Ending:
    """How a try ended that did not finish.

    Attributes:
        status: "failed" or "killed".
        error_type: The error's class name, or the signal's.
        error: What happened.
        injected: True if the failure was injected on purpose.
    """

    status: str
    error_type: str
    error: str
    injected: bool


def failed_record(context: UnitContext, error: Exception, seconds: float) -> Path:
    """A try that raised: its alert line, its record, its row (write_ending); the record's path."""
    injected = isinstance(error, InjectedFailure)
    return write_ending(
        context, Ending(FAILED, type(error).__name__, str(error), injected), seconds
    )


def stopped_record(context: UnitContext, seconds: float) -> Path:
    """A try the platform is stopping (hmrec.tick_v2.stop_signal): the same three, as "killed"."""
    return write_ending(context, Ending(KILLED, "SIGTERM", STOPPED, False), seconds)


def write_ending(context: UnitContext, ending: Ending, seconds: float) -> Path:
    """What a try that did not finish leaves: its line first, its record, its row.

    Args:
        context: The unit.
        ending: How the try ended.
        seconds: How long its work ran.

    Returns:
        The record's path.
    """
    plan = context.plan
    if plan.anchor is None:
        raise ValueError("a unit runs only inside a tick (guard found nothing to do)")
    emit_alert(
        STEP_FAILED,
        f"{context.unit} {ending.status}: {ending.error}"[:500],
        {
            "unit": context.unit,
            "anchor": plan.anchor.isoformat(),
            "attempt": plan.attempt,
            "run": context.identity.run,
        },
    )
    path = context.state.failed_file(plan.anchor, plan.attempt, context.unit, context.try_key)
    write_new_json(
        path,
        {
            **record_fields(context),
            "status": ending.status,
            "seconds": seconds,
            "error_type": ending.error_type,
            "error": ending.error[:2000],
            "injected": ending.injected,
            "failed_at_utc": utc_now(),
        },
    )
    row = task_row(context, ending.status, seconds, ending.error_type)
    write_task_row(context.state.results, row, context.try_key)
    return path
