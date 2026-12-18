"""One unit of a tick: skip it if it is finished, run it, record it last (docs/mlops_v2.md §6.3).

A unit is a task, or a shard's task ("o5-shard-t4"). The project's state decides what is finished:

    finished    its record weeks/<anchor>/a<n>/<unit>/task.json exists: the unit starts, records
                "skipped" in a row of its own (results/tasks/) and ends, so a rerun never
                computes it again
    a run       the unit's work runs; its record is written LAST, once, naming the attempt, the
                commit, the two image digests, the machine, the seconds and every file it
                committed (by key below the bucket, with sha256)
    a failure   a try that raised writes .failed/<unit>.<try>.json (the error's type and message),
                one structured line step_failed (hmrec.structured_logs), and raises: the custom
                job fails and the run ends FAILED. The unit's committed outputs stay; the next run
                of the attempt finds them committed (stage 5's code skips a committed output)

A failure injected on purpose (configs/v2/tick.yaml, failure_injection; m1's step 3): the run
parameter fail_task "<task>:<step>" makes that task raise right after that step. It is refused in
any state but the ones the config allows.

This module imports only the standard library and the tick's plain modules.
"""

import re
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.structured_logs import STEP_FAILED, emit_alert
from hmrec.tick_v2.guard import RunIdentity, TickPlan
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.records import (
    DONE,
    FAILED,
    SKIPPED,
    FileEntry,
    utc_now,
    write_new_json,
    write_task_row,
)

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


def run_unit(
    context: UnitContext,
    work: Callable[[], tuple[list[FileEntry], dict[str, Any]]],
    clock: Callable[[], float],
) -> str:
    """Run the unit once (see the module docstring); its status.

    Args:
        context: The unit.
        work: Runs the unit's work; returns the files it committed and its facts.
        clock: A monotonic clock in seconds (time.perf_counter).

    Raises:
        Exception: Whatever the work raised, after its failed record and its alert line.
    """
    plan = context.plan
    if plan.anchor is None:
        raise ValueError("a unit runs only inside a tick (guard found nothing to do)")
    record_file = context.state.task_file(plan.anchor, plan.attempt, context.unit)
    if record_file.exists():
        write_task_row(
            context.state.results,
            task_row(context, SKIPPED, 0.0, "finished before"),
            context.try_key,
        )
        return SKIPPED
    started = clock()
    try:
        files, facts = work()
    except Exception as error:
        failed_record(context, error, clock() - started)
        raise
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
    return DONE


def failed_record(context: UnitContext, error: Exception, seconds: float) -> Path:
    """The failed try's record, its row and its alert line; the record's path."""
    plan = context.plan
    if plan.anchor is None:
        raise ValueError("a unit runs only inside a tick (guard found nothing to do)")
    path = context.state.failed_file(plan.anchor, plan.attempt, context.unit, context.try_key)
    write_new_json(
        path,
        {
            **record_fields(context),
            "status": FAILED,
            "seconds": seconds,
            "error_type": type(error).__name__,
            "error": str(error)[:2000],
            "injected": isinstance(error, InjectedFailure),
            "failed_at_utc": utc_now(),
        },
    )
    write_task_row(
        context.state.results,
        task_row(context, FAILED, seconds, type(error).__name__),
        context.try_key,
    )
    emit_alert(
        STEP_FAILED,
        f"{context.unit} failed: {error}"[:500],
        {
            "unit": context.unit,
            "anchor": plan.anchor.isoformat(),
            "attempt": plan.attempt,
            "run": context.identity.run,
        },
    )
    return path
