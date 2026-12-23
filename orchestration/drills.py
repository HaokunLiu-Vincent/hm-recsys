"""What only a drill may ask of a run of the tick (v2-s6-m3; docs/mlops_v2.md §15).

m4 changes no code of the tick, so what its drills need of the pipeline's definition is built here,
with the drill states of configs/v2/tick.yaml (drills, m4's; more_drills, those of the milestones
after it, each with a prefix and a note of its own):

    the note    every task of a run on a drill state gets HMREC_ALERT_NOTE, so an alert line it
                writes says that it was provoked (hmrec.structured_logs adds it to the line)
    a limit     one task's time limit set short, for the drill of a task killed at its limit:
                {"o3-lgb": 3} in minutes, always below the config's own

A run on any other state gets no note, and a limit is refused there. The doctored inputs of a drill
need nothing here: infra/operate.sh gives their folder as the deployment's inputs_root.

This module imports only the standard library: nothing of hmrec (it runs in orchestration/'s own
environment), and hmrec.tick_v2.pipelines checks the same rules before anything is compiled.
"""

from collections.abc import Mapping
from typing import Any

ALERT_NOTE_VARIABLE = "HMREC_ALERT_NOTE"


def drills_of(tick: Mapping[str, Any], state_name: str) -> Mapping[str, Any] | None:
    """The config's drills whose prefix the state's name has; None for a state that is no drill."""
    # The trial's and the probe's configs name no drills.
    sections = [tick["drills"], *tick["more_drills"]] if "drills" in tick else []
    for section in sections:
        if state_name.startswith(str(section["prefix"])):
            return section
    return None


def is_drill(tick: Mapping[str, Any], state_name: str) -> bool:
    """True for a drill state (its name has the prefix of one of the config's drills)."""
    return drills_of(tick, state_name) is not None


def alert_note(tick: Mapping[str, Any], state_name: str) -> list[dict[str, str]]:
    """The note as a task's environment: one variable on a drill state, none on any other."""
    drills = drills_of(tick, state_name)
    if drills is None:
        return []
    return [{"name": ALERT_NOTE_VARIABLE, "value": str(drills["note"])}]


def with_limits(
    tick: Mapping[str, Any], state_name: str, limits: Mapping[str, int]
) -> dict[str, Any]:
    """The tick's config with the time limits a drill asks for; unchanged without any.

    Raises:
        ValueError: If the state is no drill's, or a limit names an unknown task or is not below
            the config's own.
    """
    if not limits:
        return dict(tick)
    if not is_drill(tick, state_name):
        raise ValueError(f"a time limit is set only for a drill, not for {state_name}")
    tasks = dict(tick["tasks"])
    for task, minutes in limits.items():
        if task not in tasks:
            raise ValueError(f"the tick has no task {task!r}")
        own = int(tasks[task]["timeout_minutes"])
        if not 1 <= int(minutes) < own:
            raise ValueError(f"a drill's limit of {task} is 1 to {own - 1} minutes, got {minutes}")
        tasks[task] = {**tasks[task], "timeout_minutes": int(minutes)}
    return {**tick, "tasks": tasks}
