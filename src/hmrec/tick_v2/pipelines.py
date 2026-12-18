"""The states a pipeline of stage 6 may run on, from its own config (infra/operate.sh's check).

    trial   configs/v2/orchestrator_trial.yaml, its states (v2-s6-m0)
    tick    configs/v2/tick.yaml, its pipeline states (v2-s6-m1)
    probe   configs/v2/quota_probe.yaml, its one scratch state (v2-s6-m1)

infra/operate.sh v2-pipeline-submit and v2-schedule-create refuse any other state before they
compile anything. This module imports only the standard library, yaml and the tick's settings.
"""

import yaml

from hmrec.paths import ProjectPaths
from hmrec.tick_v2.settings import load_tick_settings


def allowed_states(project: ProjectPaths, pipeline: str) -> tuple[str, ...]:
    """The states ("<folder>/<name>") the pipeline may run on.

    Raises:
        ValueError: For an unknown pipeline.
    """
    if pipeline == "trial":
        trial = yaml.safe_load(project.orchestrator_trial_config_file.read_text(encoding="utf-8"))
        return tuple(str(state) for state in trial["states"].values())
    if pipeline == "tick":
        settings = load_tick_settings(project.tick_config_file)
        return tuple(f"{settings.state_folder}/{state.name}" for state in settings.states.values())
    if pipeline == "probe":
        probe = yaml.safe_load(project.quota_probe_config_file.read_text(encoding="utf-8"))
        return (str(probe["state"]),)
    raise ValueError(f"unknown pipeline {pipeline!r}; known: trial, tick, probe")
