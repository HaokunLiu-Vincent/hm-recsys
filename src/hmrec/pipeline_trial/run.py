"""One task of the orchestrator's trial: its context, its dispatch, its output and its log line.

docs/mlops_v2.md §17 (v2-s6-m0). `scripts/v2_pipeline_trial.py` parses the arguments and
calls these functions; a step of the Vertex AI pipeline runs that script in the project's
image, as a custom job.

The attempt's key comes from the pipeline task's id, which the orchestrator puts into the
task's arguments (`{{$.pipeline_task_uuid}}`). It keys the job record of hmrec.job_once and
the attempt's record. If the orchestrator left the placeholder unresolved, the key is made
from random bytes and the record says so: that is a finding of the trial, not a failure.

This module imports only the standard library, hmrec.v2_runtime, hmrec.structured_logs and
hmrec.pipeline_trial; the GPU task imports hmrec.pipeline_trial.gpu (torch) inside its branch.
"""

import json
import re
import secrets
from collections.abc import Mapping
from pathlib import Path

from hmrec.pipeline_trial.settings import (
    TASK_AFTER_FAILURE,
    TASK_DECIDE,
    TASK_FAIL,
    TASK_GPU,
    TASK_ITEM,
    TASK_ITEMS,
    TASK_NAMES,
    TrialSettings,
)
from hmrec.pipeline_trial.tasks import (
    STATUS_FAILED,
    Attempt,
    FailureOnPurpose,
    Outcome,
    after_failure_task,
    decide_task,
    fail_task,
    items_task,
    marker_task,
)
from hmrec.structured_logs import SEVERITY_ERROR, SEVERITY_INFO, json_line
from hmrec.v2_runtime import V2Runtime

# A resolved task id: lowercase letters, digits and hyphens (a UUID). A placeholder the
# orchestrator did not resolve still holds "{{".
RESOLVED_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,99}$")
# Vertex AI resolves {{$.pipeline_task_uuid}} to the task's id, a signed 64-bit integer, not a
# UUID: about half the tasks of the trial's runs of 2026-12-17 had a negative one, such as
# "-2279463577779699712". job_once's key starts with a letter or a digit, so the minus sign
# becomes "n" ("n2279463577779699712"); neither a positive id nor a UUID holds an "n".
NEGATIVE_ID = re.compile(r"^-[0-9]{1,19}$")
NEGATIVE_PREFIX = "n"
UNRESOLVED = "unresolved"
# Vertex AI sets this in a custom job's container (the job's numeric id), if at all.
CUSTOM_JOB_ID_VARIABLE = "CLOUD_ML_JOB_ID"
NOT_SET = "not set"


def unit_of(task: str, item: str) -> str:
    """The unit a task's marker is named by: the loop item for `item`, else the task.

    Raises:
        ValueError: For an unknown task, an item task without an item, or an item given
            to another task.
    """
    if task not in TASK_NAMES:
        raise ValueError(f"the trial has no task {task!r}; expected one of {TASK_NAMES}")
    if task == TASK_ITEM:
        if not RESOLVED_ID.fullmatch(item):
            raise ValueError(f"the task item needs an item in a-z, 0-9 and -, got {item!r}")
        return item
    if item != "":
        raise ValueError(f"only the task item takes an item, got one for {task}")
    return task


def attempt_key(unit: str, task_id: str) -> tuple[str, bool]:
    """The attempt's key and whether the task id was resolved.

    Returns:
        ("{unit}-{task_id}", True) for a resolved id; ("{unit}-n{digits}", True) for a
        negative one ("-{digits}"); ("{unit}-unresolved-{8 hex}", False) otherwise. Every
        form matches hmrec.job_once's key pattern.
    """
    if NEGATIVE_ID.fullmatch(task_id):
        return f"{unit}-{NEGATIVE_PREFIX}{task_id[1:]}", True
    if RESOLVED_ID.fullmatch(task_id):
        return f"{unit}-{task_id}", True
    return f"{unit}-{UNRESOLVED}-{secrets.token_hex(4)}", False


def process_fields(
    runtime: V2Runtime, commit: str, milestone: str, environment: Mapping[str, str]
) -> dict[str, str]:
    """The fields of this process that every record and log line of the attempt holds."""
    return {
        "milestone": milestone,
        "git_commit": commit,
        "machine_type": runtime.machine_type,
        "logical_cpus": str(runtime.logical_cpus),
        "num_threads": str(runtime.num_threads),
        "thread_source": runtime.thread_source,
        "image_digest": runtime.image_digest,
        "device": runtime.device,
        "accelerator": runtime.accelerator,
        "custom_job_id": environment.get(CUSTOM_JOB_ID_VARIABLE, NOT_SET),
    }


def run_task(attempt: Attempt, settings: TrialSettings, fail: bool) -> Outcome:
    """Run the attempt's task (see hmrec.pipeline_trial.tasks).

    Raises:
        FailureOnPurpose: From the task fail, when `fail` is True.
    """
    task = attempt.task
    if task == TASK_ITEMS:
        return items_task(attempt, settings.loop_items)
    if task == TASK_DECIDE:
        return decide_task(attempt, settings.loop_items)
    if task == TASK_FAIL:
        return fail_task(attempt, fail)
    if task == TASK_ITEM:
        return marker_task(attempt, hold_seconds=settings.hold_seconds)
    if task == TASK_AFTER_FAILURE:
        # The units that write a marker: items and decide only read the state.
        readers = (TASK_ITEMS, TASK_DECIDE, TASK_ITEM, TASK_AFTER_FAILURE)
        units = [name for name in settings.tasks if name not in readers]
        return after_failure_task(attempt, [*units, *settings.loop_items])
    if task == TASK_GPU:
        # Torch side: imported here only, so that the other tasks never load torch.
        from hmrec.pipeline_trial.gpu import gpu_fields

        return marker_task(attempt, details=gpu_fields())
    return marker_task(attempt)


def write_output(path: Path, outcome: Outcome) -> None:
    """Write the task's output parameter: a JSON list (items) or plain text (decide).

    Raises:
        ValueError: If the task has no output.
    """
    if outcome.output is None:
        raise ValueError("this task has no output parameter")
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(outcome.output, list):
        path.write_text(json.dumps(outcome.output), encoding="utf-8")
    else:
        path.write_text(outcome.output, encoding="utf-8")


def outcome_line(attempt: Attempt, outcome: Outcome, key_resolved: bool) -> str:
    """The attempt's one JSON log line (must-show 9: does it arrive as jsonPayload?)."""
    output = outcome.output
    fields: dict[str, str | int | float | bool] = {
        "trial_task": attempt.task,
        "trial_unit": attempt.unit,
        "trial_status": outcome.status,
        "attempt": attempt.key,
        "run_id": attempt.run_id,
        "task_id_resolved": key_resolved,
        **attempt.fields,
    }
    if output is not None:
        fields["trial_output"] = ",".join(output) if isinstance(output, list) else output
    return json_line(SEVERITY_INFO, f"trial {attempt.unit}: {outcome.status}", fields)


def failure_line(attempt: Attempt, failure: FailureOnPurpose) -> str:
    """The JSON log line of the task that failed on purpose (severity ERROR)."""
    fields: dict[str, str | int | float | bool] = {
        "trial_task": attempt.task,
        "trial_unit": attempt.unit,
        "trial_status": STATUS_FAILED,
        "attempt": attempt.key,
        "run_id": attempt.run_id,
        **attempt.fields,
    }
    return json_line(SEVERITY_ERROR, str(failure), fields)
