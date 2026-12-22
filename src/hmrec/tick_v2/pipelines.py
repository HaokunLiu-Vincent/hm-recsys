"""The states a pipeline of stage 6 may run on, from its own config (infra/operate.sh's check).

    trial         configs/v2/orchestrator_trial.yaml, its states (v2-s6-m0)
    tick          configs/v2/tick.yaml, its pipeline states and the drill states (v2-s6-m1, m3)
    tick-chains   the drill states only: guard, c1-ingest and the two chains' tasks of the tick, for
                  the chains' recovery after a withdrawn release (drill 7 of v2-s6-m4; v2-s6-m3)
    probe         configs/v2/quota_probe.yaml, its one scratch state (v2-s6-m1)

infra/operate.sh v2-pipeline-submit and v2-schedule-create refuse any other state before they
compile anything. What a run may ask for beyond its parameters (check_run_options) is a drill's
alone: one task's time limit set short, and a doctored inputs folder.

This module imports only the standard library, yaml and the tick's settings.
"""

import re
from collections.abc import Mapping

import yaml

from hmrec.paths import ProjectPaths
from hmrec.tick_v2.layout import STATE_NAME
from hmrec.tick_v2.settings import load_tick_settings

TICK_PIPELINES = ("tick", "tick-chains")
INPUTS_SUFFIX = re.compile(r"^-[a-z0-9-]*inputs$")


def allowed_states(project: ProjectPaths, pipeline: str) -> tuple[str, ...]:
    """The states ("<folder>/<name>") the pipeline may run on.

    Raises:
        ValueError: For an unknown pipeline.
    """
    if pipeline == "trial":
        trial = yaml.safe_load(project.orchestrator_trial_config_file.read_text(encoding="utf-8"))
        return tuple(str(state) for state in trial["states"].values())
    if pipeline in TICK_PIPELINES:
        settings = load_tick_settings(project.tick_config_file)
        names = [state.name for state in settings.states.values()]
        if pipeline == "tick-chains":
            names = list(settings.drills.names)
        return tuple(f"{settings.state_folder}/{name}" for name in names)
    if pipeline == "probe":
        probe = yaml.safe_load(project.quota_probe_config_file.read_text(encoding="utf-8"))
        return (str(probe["state"]),)
    raise ValueError(
        f"unknown pipeline {pipeline!r}; known: trial, {', '.join(TICK_PIPELINES)}, probe"
    )


def check_run_options(
    project: ProjectPaths, run: tuple[str, str], limits: Mapping[str, int], inputs: str
) -> None:
    """Refuse a short time limit or other inputs outside a drill (docs/mlops_v2.md §15).

    Args:
        project: The repository's paths.
        run: (the pipeline, its state "<folder>/<name>").
        limits: A task's time limit in minutes, by task ({} for none).
        inputs: The folder of the bucket the tasks read their inputs from ("" for inputs/).

    Raises:
        ValueError: If one is given for a state that is no drill's; if a limit names an unknown
            task or is not below the task's own; or if the inputs are not a folder of the same
            drill state ("<state>-inputs", "<state>-...-inputs").
    """
    if not limits and not inputs:
        return
    pipeline, state = run
    settings = load_tick_settings(project.tick_config_file)
    folder, name = state.split("/", 1)
    if pipeline not in TICK_PIPELINES or not settings.is_drill(name):
        raise ValueError(f"a time limit or other inputs are a drill's alone, not {state}'s")
    for task, minutes in limits.items():
        if task not in settings.tasks:
            raise ValueError(f"the tick has no task {task!r}")
        own = settings.tasks[task].timeout_minutes
        if not 1 <= minutes < own:
            raise ValueError(f"a drill's limit of {task} is 1 to {own - 1} minutes, got {minutes}")
    if inputs:
        parent, _, other = inputs.partition("/")
        belongs = other.startswith(name) and INPUTS_SUFFIX.match(other.removeprefix(name))
        if parent != folder or not belongs or not STATE_NAME.match(other):
            raise ValueError(f"a drill's inputs are {state}-inputs, not {inputs!r}")
