"""CLI for v2-s6-m0: one task of the orchestrator's trial (docs/mlops_v2.md §17).

A step of the Vertex AI pipeline `orchestration/trial.py` runs this script in the project's
image, as a custom job; it is never run by hand:

    python scripts/v2_pipeline_trial.py --task items --run-id <run> --task-id <task> \
        --output <the output parameter's file>

The trial's state root comes from the environment (HMREC_PIPELINE_STATE_ROOT, a state below
scratch/ of the v2 bucket), as for every v2 job; so do the runtime fields (machine type,
threads, image digest, milestone). The work runs once per pipeline task (hmrec.job_once,
keyed by the task's id). It computes nothing of the system.

Exit code 0: the task did its one thing. 1: the task fail failed on purpose (fail=true).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from hmrec.git_state import git_state
from hmrec.job_once import JOB_KEY_VARIABLE, run_once
from hmrec.logging_utils import setup_logging
from hmrec.paths import get_paths, tick_root_paths
from hmrec.pipeline_trial.run import (
    attempt_key,
    failure_line,
    outcome_line,
    process_fields,
    run_task,
    unit_of,
    write_output,
)
from hmrec.pipeline_trial.settings import TASK_NAMES, load_trial_settings
from hmrec.pipeline_trial.tasks import Attempt, FailureOnPurpose
from hmrec.structured_logs import write_line
from hmrec.v2_runtime import (
    load_v2_runtime_config,
    read_v2_milestone,
    read_v2_runtime,
    require_v2_state_root,
)

SCRIPT = "scripts/v2_pipeline_trial.py"


def parse_args() -> argparse.Namespace:
    """The task, the orchestrator's ids, and the task's own options."""
    parser = argparse.ArgumentParser(description="One task of the orchestrator's trial (v2-s6-m0)")
    parser.add_argument("--task", required=True, choices=TASK_NAMES)
    parser.add_argument("--run-id", required=True, help="the pipeline run's id")
    parser.add_argument("--task-id", required=True, help="the pipeline task's id")
    parser.add_argument("--item", default="", help="the loop item (task item only)")
    parser.add_argument("--fail", choices=("true", "false"), default="false")
    parser.add_argument("--output", type=Path, default=None, help="the output parameter's file")
    return parser.parse_args()


def build_attempt(args: argparse.Namespace) -> tuple[Attempt, bool]:
    """Check that this is a v2 job of the trial, and build the attempt and its key's status.

    Raises:
        ValueError: Outside a v2 job, outside the trial's states, in another milestone.
        RuntimeError: If the code differs from its commit.
    """
    project = get_paths()
    paths = tick_root_paths(project, os.environ, calibration=False)
    state_root = paths.pipeline_state_dir
    runtime = read_v2_runtime(os.environ, project.v2_runtime_config_file)
    if runtime is None:
        raise ValueError(
            "the trial runs as a v2 job only (HMREC_V2_THREADS, HMREC_V2_MACHINE_TYPE)"
        )
    folders = load_v2_runtime_config(project.v2_runtime_config_file).state_folders
    require_v2_state_root(state_root, project.project_root, False, folders)
    settings = load_trial_settings(project.orchestrator_trial_config_file)
    state = f"{state_root.parent.name}/{state_root.name}"
    if state not in settings.states.values():
        raise ValueError(f"the trial writes only its states {sorted(settings.states.values())}")
    milestone = read_v2_milestone(os.environ)
    if milestone != settings.milestone:
        raise ValueError(f"the trial runs in a job of {settings.milestone}, got {milestone!r}")
    commit, dirty = git_state(project.project_root, project.results_root)
    if dirty:
        raise RuntimeError(f"the code differs from commit {commit}; commit first, then run")
    unit = unit_of(args.task, args.item)
    key, resolved = attempt_key(unit, args.task_id)
    attempt = Attempt(
        state_root=state_root,
        task=args.task,
        unit=unit,
        key=key,
        run_id=args.run_id,
        task_id=args.task_id,
        fields=process_fields(runtime, commit, milestone, os.environ),
    )
    return attempt, resolved


def main() -> int:
    """Run one task of the trial once per pipeline task; return the exit code."""
    setup_logging(logging.INFO)
    args = parse_args()
    attempt, resolved = build_attempt(args)
    settings = load_trial_settings(get_paths().orchestrator_trial_config_file)

    def work() -> int:
        try:
            outcome = run_task(attempt, settings, fail=args.fail == "true")
        except FailureOnPurpose as failure:
            write_line(failure_line(attempt, failure))
            return 1
        if args.output is not None:
            write_output(args.output, outcome)
        write_line(outcome_line(attempt, outcome, resolved))
        return 0

    environment = {**os.environ, JOB_KEY_VARIABLE: attempt.key}
    return run_once(attempt.state_root / "jobs", environment, SCRIPT, work)


if __name__ == "__main__":
    sys.exit(main())
