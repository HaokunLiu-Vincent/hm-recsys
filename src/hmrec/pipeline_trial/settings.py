"""The settings of the orchestrator's trial (configs/v2/orchestrator_trial.yaml; v2-s6-m0).

docs/mlops_v2.md §17: a toy pipeline on Vertex AI Pipelines that computes nothing of the
system. The same file is read by the pipeline definition (orchestration/trial.py), which
builds the run's graph from it; this module reads what the TASKS need: the task names, the
loop's items and hold time, and the milestone.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.config import (
    check_keys,
    get_bool,
    get_float,
    get_int,
    get_mapping,
    get_str,
    get_str_list,
    load_yaml,
    require_positive,
)

MILESTONE = "v2-s6-m0"

# The trial's tasks, in the order of docs/mlops_v2.md §17.1. The script refuses any other name.
TASK_CPU = "cpu"
TASK_GPU = "gpu"
TASK_ITEMS = "items"
TASK_ITEM = "item"
TASK_DECIDE = "decide"
TASK_BRANCH_A = "branch-a"
TASK_BRANCH_B = "branch-b"
TASK_FAIL = "fail"
TASK_AFTER_FAILURE = "after-failure"
TASK_NAMES = (
    TASK_CPU,
    TASK_GPU,
    TASK_ITEMS,
    TASK_ITEM,
    TASK_DECIDE,
    TASK_BRANCH_A,
    TASK_BRANCH_B,
    TASK_FAIL,
    TASK_AFTER_FAILURE,
)
# The two values of decide's output; branch-a runs on the first, branch-b on the second.
CHOICE_A = "a"
CHOICE_B = "b"

TOP_KEYS = {
    "milestone",
    "status",
    "pipeline",
    "states",
    "pipeline_root_folder",
    "machines",
    "tasks",
    "loop",
    "failure_policy",
    "caching",
    "retries",
    "runs",
    "must_show",
    "permission_rounds_before_asking",
    "prices",
    "cap_usd",
}
TASK_KEYS = {
    "machine",
    "timeout_minutes",
    "minutes",
    "after",
    "loop",
    "condition",
    "ignore_upstream_failure",
}


@dataclass(frozen=True)
class TrialTask:
    """One task of the trial's graph.

    Attributes:
        name: The task's name (one of TASK_NAMES).
        machine: The key of its machine in `machines` ("cpu" or "gpu").
        timeout_minutes: The custom job's time limit.
        minutes: The planned minutes of a running machine (the job plan).
        after: The tasks it waits for.
        loop: The task whose output list it loops over, or "" if none.
        condition: The value of decide's output it runs on, or "" if none.
        ignore_upstream_failure: True if it runs although a task it waits for failed.
    """

    name: str
    machine: str
    timeout_minutes: int
    minutes: float
    after: tuple[str, ...]
    loop: str
    condition: str
    ignore_upstream_failure: bool


@dataclass(frozen=True)
class TrialSettings:
    """What the trial's tasks read of configs/v2/orchestrator_trial.yaml.

    Attributes:
        milestone: "v2-s6-m0".
        pipeline: The pipeline's name ("trial").
        states: Run kind ("hand", "schedule") -> state below the v2 bucket ("scratch/<name>").
        tasks: Task name -> its settings, in the file's order.
        loop_items: The first run's loop items.
        parallelism: The most loop items that run at once.
        hold_seconds: How long an item holds its slot.
        permission_rounds_before_asking: Refused permissions added before the agent asks.
        cap_usd: m0's cap.
    """

    milestone: str
    pipeline: str
    states: Mapping[str, str]
    tasks: Mapping[str, TrialTask]
    loop_items: tuple[str, ...]
    parallelism: int
    hold_seconds: int
    permission_rounds_before_asking: int
    cap_usd: float


def parse_task(name: str, raw: Mapping[str, Any]) -> TrialTask:
    """One task of `tasks`; fail on an unknown key, name or machine."""
    where = f"tasks.{name}"
    if name not in TASK_NAMES:
        raise ValueError(f"{where}: the trial has no task {name!r}; expected one of {TASK_NAMES}")
    unknown = set(raw) - TASK_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    timeout_minutes = get_int(raw, "timeout_minutes", where)
    require_positive(timeout_minutes, f"{where}.timeout_minutes")
    minutes = get_float(raw, "minutes", where)
    require_positive(minutes, f"{where}.minutes")
    after = get_str_list(raw, "after", where) if "after" in raw else ()
    ignore = (
        get_bool(raw, "ignore_upstream_failure", where)
        if "ignore_upstream_failure" in raw
        else False
    )
    return TrialTask(
        name=name,
        machine=get_str(raw, "machine", where),
        timeout_minutes=timeout_minutes,
        minutes=minutes,
        after=after,
        loop=get_str(raw, "loop", where) if "loop" in raw else "",
        condition=get_str(raw, "condition", where) if "condition" in raw else "",
        ignore_upstream_failure=ignore,
    )


def parse_tasks(raw: Mapping[str, Any], machines: Mapping[str, Any]) -> dict[str, TrialTask]:
    """Every task, checked: a known machine, known dependencies, every task present."""
    tasks = {str(name): parse_task(str(name), value) for name, value in raw.items()}
    missing = set(TASK_NAMES) - set(tasks)
    if missing:
        raise ValueError(f"tasks: the trial needs every task; missing {sorted(missing)}")
    for task in tasks.values():
        if task.machine not in machines:
            raise ValueError(f"tasks.{task.name}: unknown machine {task.machine!r}")
        unknown = set(task.after) - set(tasks)
        if unknown:
            raise ValueError(f"tasks.{task.name}: waits for unknown tasks {sorted(unknown)}")
        if task.condition not in ("", CHOICE_A, CHOICE_B):
            raise ValueError(f"tasks.{task.name}: a condition is {CHOICE_A!r} or {CHOICE_B!r}")
    return tasks


def parse_trial_settings(raw: Mapping[str, Any]) -> TrialSettings:
    """Build the settings from the parsed file; fail on anything unexpected."""
    check_keys(raw, TOP_KEYS, "orchestrator_trial")
    milestone = get_str(raw, "milestone", "orchestrator_trial")
    if milestone != MILESTONE:
        raise ValueError(f"orchestrator_trial: milestone is {MILESTONE}, got {milestone}")
    if get_str(raw, "status", "orchestrator_trial") != "final":
        raise ValueError("orchestrator_trial: the trial runs only from the final config")
    states_raw = get_mapping(raw, "states", "orchestrator_trial")
    states = {str(kind): str(state) for kind, state in states_raw.items()}
    for kind, state in states.items():
        if not state.startswith("scratch/"):
            raise ValueError(f"states.{kind}: the trial's states lie below scratch/, got {state}")
    loop = get_mapping(raw, "loop", "orchestrator_trial")
    check_keys(loop, {"items", "parallelism", "hold_seconds"}, "loop")
    parallelism = get_int(loop, "parallelism", "loop")
    require_positive(parallelism, "loop.parallelism")
    hold_seconds = get_int(loop, "hold_seconds", "loop")
    rounds = get_int(raw, "permission_rounds_before_asking", "orchestrator_trial")
    machines = get_mapping(raw, "machines", "orchestrator_trial")
    tasks = parse_tasks(get_mapping(raw, "tasks", "orchestrator_trial"), machines)
    return TrialSettings(
        milestone=milestone,
        pipeline=get_str(raw, "pipeline", "orchestrator_trial"),
        states=states,
        tasks=tasks,
        loop_items=get_str_list(loop, "items", "loop"),
        parallelism=parallelism,
        hold_seconds=hold_seconds,
        permission_rounds_before_asking=rounds,
        cap_usd=get_float(raw, "cap_usd", "orchestrator_trial"),
    )


def load_trial_settings(path: Path) -> TrialSettings:
    """Read configs/v2/orchestrator_trial.yaml (hmrec.paths: orchestrator_trial_config_file)."""
    return parse_trial_settings(load_yaml(path))
