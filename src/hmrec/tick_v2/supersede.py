"""The supersede command: close an open attempt that new code replaces (docs/mlops_v2.md §6.3).

Added to the design on 2026-12-18 (the user's decision, after the T4 tick's first run of v2-s6-m1
failed on a bug of the tick's code). An attempt is continued only with the code it was opened
with (hmrec.tick_v2.guard.require_same_code), so a fix leaves the open attempt with no way to
close: this command is that way. Like a withdrawal, each use is a person's decision, run as a
recorded job (scripts/v2_tick.py --supersede, through infra/operate.sh v2-submit).

    what it writes   superseded.json in the attempt's folder of the pipeline state, once: the
                     reason, the commit (and image digests) that opened the attempt, the commit
                     (and image digest) of the job that supersedes it, the time, and the units
                     the attempt had finished; then one row of the pipeline state's
                     results/monitoring.csv (signal "attempt_superseded")
    what it refuses  an attempt that does not exist; an attempt that has published (a release is
                     withdrawn, never superseded); an attempt that is closed already (superseded,
                     refused, or a close-only tick whose close tasks are all done); an empty reason
    what it leaves   everything else: the attempt's records and its work state stay as the
                     record of what happened (retention treats them like any other closed
                     attempt's). guard then treats the attempt as closed, and the next run of the
                     anchor opens the next attempt from nothing: no output of a superseded
                     attempt is ever reused.

This module imports only the standard library, hmrec.csv_records and the tick's plain modules.
"""

from dataclasses import dataclass
from datetime import date
from typing import Any

from hmrec.csv_records import append_row
from hmrec.tick_v2.guard import SUPERSEDED_FILE, RunIdentity, attempt_closed
from hmrec.tick_v2.layout import TASK_FILE, PipelineState, release_id
from hmrec.tick_v2.monitoring import MONITORING_COLUMNS, MONITORING_TABLE, NOTHING
from hmrec.tick_v2.records import read_json, utc_now, write_new_json
from hmrec.tick_v2.settings import TickSettings

SIGNAL = "attempt_superseded"
LAYER = "attempt"


@dataclass(frozen=True)
class SupersedeRequest:
    """A person's decision to supersede one attempt.

    Attributes:
        anchor: The tick's anchor.
        attempt: The attempt's number.
        reason: Why (in words; it goes into the record and the monitoring row).
    """

    anchor: date
    attempt: int
    reason: str


def refusal(state: PipelineState, request: SupersedeRequest) -> str:
    """Why the attempt may not be superseded ("" if it may)."""
    anchor, attempt = request.anchor, request.attempt
    if not request.reason.strip():
        return "a supersede names its reason"
    if not state.attempt_file(anchor, attempt).exists():
        return f"there is no attempt {attempt} at {anchor.isoformat()}"
    if state.manifest_file(release_id(anchor, attempt)).exists():
        return (f"attempt {attempt} at {anchor.isoformat()} has published: a release is "
                f"withdrawn, never superseded")  # fmt: skip
    kind = str(read_json(state.attempt_file(anchor, attempt))["kind"])
    if attempt_closed(state, anchor, attempt, kind):
        return f"attempt {attempt} at {anchor.isoformat()} is closed already"
    return ""


def finished_units(state: PipelineState, anchor: date, attempt: int) -> list[str]:
    """The units of the attempt whose record task.json exists, sorted."""
    folder = state.attempt_dir(anchor, attempt)
    return sorted(path.parent.name for path in folder.glob(f"*/{TASK_FILE}"))


def supersede_attempt(
    settings: TickSettings, state: PipelineState, request: SupersedeRequest, identity: RunIdentity
) -> dict[str, Any]:
    """Supersede one open attempt (see the module docstring); the record written.

    Raises:
        ValueError: With the refusal, before anything is written.
    """
    problem = refusal(state, request)
    if problem:
        raise ValueError(problem)
    opened = read_json(state.attempt_file(request.anchor, request.attempt))
    now = utc_now()
    record = {
        "anchor": request.anchor.isoformat(),
        "week": opened["week"],
        "attempt": request.attempt,
        "kind": opened["kind"],
        "work_state": opened["work_state"],
        "reason": request.reason,
        "opened_by_commit": opened["git_commit"],
        "opened_with_digests": [opened["pipeline_digest"], opened["gpu_digest"]],
        "superseded_by_commit": identity.git_commit,
        "superseded_with_digest": identity.pipeline_digest,
        "superseded_by_job": identity.run,
        "finished_units": finished_units(state, request.anchor, request.attempt),
        "superseded_at_utc": now,
    }
    write_new_json(state.attempt_dir(request.anchor, request.attempt) / SUPERSEDED_FILE, record)
    append_row(state.results / MONITORING_TABLE, MONITORING_COLUMNS, {
        "recorded_at_utc": now, "anchor": record["anchor"], "week": str(opened["week"]),
        "mode": settings.state(state.root.name).mode, "layer": LAYER, "signal": SIGNAL,
        "value": str(request.attempt), "history_weeks": "0", "mean": "", "raised": NOTHING,
        "source": f"scripts/v2_tick.py --supersede, a person's decision: {request.reason}",
    })  # fmt: skip
    return record
