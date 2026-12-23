"""What a drill's run changes in the compiled spec of its control (docs/mlops_v2.md §14.4, §15).

Neither m4 nor m5 changes the tick's definition in orchestration/ or a config it reads, so a run of
theirs is the control's definition with other names. This is shown for every pipeline run before it
is paid for: the spec compiled for it here (infra/operate.sh v2-pipeline-compile) is compared, value
by value, with the spec the control's K tick ran from (v2-pipeline-spec). Every difference must be
one of these; any other stops the run:

    the names    the state and the milestone, wherever the control's stand
    the images   the digests of the two images, where the run's are others than the control's (m5's
                 smoke; every run of a drill has its control's images, and then a digest that
                 differs is not known)
    the note     HMREC_ALERT_NOTE in every task's environment (a drill state's)
    the limit    the time limit of the one task the run names (--limit)
    the inputs   the folder of the doctored inputs (--inputs)

The pipeline tick-chains (drill 7) is the tick's guard and three of its tasks. It is compared task
by task: the component and the executor of each. Both specs come masked, and still hold parts of
the project's names, so a value is never written down: a row holds a kind, a count and a path.

Vertex AI does not give a spec back byte for byte: it writes 100.0 as 100, and it adds a copy of
deploymentSpec named deploymentConfig. Numbers are compared as numbers, and the copy is left out.

This module imports only the standard library.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

NAMES, NOTE, LIMIT, INPUTS, OTHER = "the names", "the note", "the limit", "the inputs", "NOT KNOWN"
IMAGES = "the images"
KINDS = (NAMES, NOTE, LIMIT, INPUTS, OTHER)
SPEC_COLUMNS = ("drill", "state", "run_name", "compared_with", "values", "difference", "count",
                "first_path")  # fmt: skip
NOTE_VARIABLE, INPUTS_VARIABLE = "HMREC_ALERT_NOTE", "HMREC_PIPELINE_INPUTS_ROOT"
ABSENT = "(absent)"
API_COPY = "deploymentConfig"  # Vertex AI's own copy of deploymentSpec, in its answer only
TASK_PARTS = ("components", "deploymentSpec")  # where a task's component and executor lie


@dataclass(frozen=True)
class RunNames:
    """What a run of the tick names.

    Attributes:
        state: Its pipeline state's name, e.g. "s6m4-drill-2".
        milestone: e.g. "v2-s6-m4".
        note: The note of a drill's alert lines ("" outside a drill).
        limits: Task -> minutes, for a task whose time limit the run sets short.
        inputs: The state that holds the doctored inputs, or "".
        images: The digests of its pipeline and its gpu image; () if both runs have the same.
    """

    state: str
    milestone: str
    note: str = ""
    limits: Mapping[str, int] | None = None
    inputs: str = ""
    images: tuple[str, ...] = ()


def flat(node: Any, path: str = "") -> dict[str, str]:
    """Every value of a spec by its path; a list of {"name": ...} is read by the names.

    So a variable added to a task's environment is one new path, and moves no other.
    """
    if isinstance(node, Mapping):
        found: dict[str, str] = {}
        for key, value in node.items():
            found |= flat(value, f"{path}/{key}")
        return found
    if isinstance(node, list):
        found = {}
        for position, value in enumerate(node):
            named = isinstance(value, Mapping) and set(value) == {"name", "value"}
            found |= flat(value["value"] if named else value,
                          f"{path}/{value['name'] if named else position}")  # fmt: skip
        return found
    number = isinstance(node, int | float) and not isinstance(node, bool)
    return {path: json.dumps(float(node) if number else node)}


def kind_of(path: str, smoke: str, mine: str, names: tuple[RunNames, RunNames]) -> str:
    """The kind of one difference (see the module docstring).

    Args:
        path: Where it is.
        smoke: The smoke's value, as JSON text, or ABSENT.
        mine: The drill's.
        names: The smoke's run and the drill's.
    """
    theirs, ours = names
    renamed = smoke.replace(theirs.state, ours.state).replace(theirs.milestone, ours.milestone)
    if renamed == mine:
        return NAMES
    for old, new in zip(theirs.images, ours.images, strict=True):
        renamed = renamed.replace(old, new)
    if renamed == mine:
        return IMAGES
    last = path.rsplit("/", 1)[-1]
    if last == NOTE_VARIABLE and smoke == ABSENT and mine == json.dumps(ours.note):
        return NOTE
    if last == INPUTS_VARIABLE and ours.inputs and mine.endswith(f'/{ours.inputs}"'):
        return INPUTS
    for task, minutes in (ours.limits or {}).items():
        if f"/comp-{task}/" in path and "/timeout/" in path and mine == f'"{60 * minutes}s"':
            return LIMIT
    return OTHER


def of_tasks(values: Mapping[str, str], tasks: set[str]) -> dict[str, str]:
    """The values of these tasks' own components and executors."""
    wanted = tuple(part for task in tasks for part in (f"/comp-{task}/", f"/exec-{task}/"))
    return {
        path: value
        for path, value in values.items()
        if path.split("/")[1] in TASK_PARTS and any(part in path for part in wanted)
    }


def custom_job_tasks(spec: Mapping[str, Any]) -> set[str]:
    """The tasks of a spec that have an executor."""
    return {name.removeprefix("exec-") for name in spec["deploymentSpec"]["executors"]}


def spec_rows(
    smoke: Mapping[str, Any],
    mine: Mapping[str, Any],
    names: tuple[RunNames, RunNames],
    only_tasks: bool = False,
) -> list[dict[str, str]]:
    """How many values differ, by kind: one row of (values, difference, count, first_path) each.

    Args:
        smoke: The spec the control's K tick ran from.
        mine: The spec compiled for the drill's run.
        names: The control's run and the drill's. Rows of the kind IMAGES are there only if the two
            name their images.
        only_tasks: Compare the drill's tasks one by one, not the whole pipelines (tick-chains).
    """
    theirs, ours = (flat({part: value for part, value in spec.items() if part != API_COPY})
                    for spec in (smoke, mine))  # fmt: skip
    if only_tasks:
        tasks = custom_job_tasks(mine)
        theirs, ours = of_tasks(theirs, tasks), of_tasks(ours, tasks)
    kinds = (NAMES, IMAGES, *KINDS[1:]) if names[1].images else KINDS
    paths: dict[str, list[str]] = {kind: [] for kind in kinds}
    for path in sorted({*theirs, *ours}):
        old, new = theirs.get(path, ABSENT), ours.get(path, ABSENT)
        if old != new:
            paths[kind_of(path, old, new, names)].append(path)
    return [
        {"values": str(len(ours)), "difference": kind, "count": str(len(found)),
         "first_path": found[0] if found else ""}
        for kind, found in paths.items()
    ]  # fmt: skip


def unknown(rows: list[dict[str, str]]) -> int:
    """How many differences are of no known kind (0 for a run that may start)."""
    return sum(int(row["count"]) for row in rows if row["difference"] == OTHER)
