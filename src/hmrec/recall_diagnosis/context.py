"""What a process of the recall diagnosis checks before it starts (v2-s1-m1).

Both parts run only as v2 jobs (docs/proposal.md §7): a v2 runtime in the environment
(HMREC_V2_THREADS, HMREC_V2_MACHINE_TYPE, HMREC_IMAGE_DIGEST), the inputs and a v2 state
root from HMREC_PIPELINE_INPUTS_ROOT and HMREC_PIPELINE_STATE_ROOT, and committed code.

Part B runs each step in its own process (run_steps_in_processes), as the weekly
pipeline does, so that every step's true peak is its own.

This module imports neither polars, torch nor lightgbm.
"""

import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hmrec.config import BaseConfig, load_base_config
from hmrec.logging_utils import get_logger
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths, recall_diagnosis_paths
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import (
    V2Runtime,
    load_v2_runtime_config,
    read_v2_runtime,
    require_v2_state_root,
    with_v2_runtime,
)

LOGGER = get_logger("recall_diagnosis.context")


@dataclass(frozen=True)
class V2Process:
    """The paths, the runtime and the base config of a v2 process of the diagnosis."""

    paths: RecallDiagnosisPaths
    runtime: V2Runtime
    base: BaseConfig


def load_v2_process(project: ProjectPaths, environment: Mapping[str, str]) -> V2Process:
    """Check that this is a v2 process with a v2 state root, and read its settings.

    Raises:
        ValueError: If the roots are missing, the process has no v2 runtime, or the
            state root is not directly in one of the state folders of the v2 bucket.
    """
    paths = recall_diagnosis_paths(project, environment)
    runtime = read_v2_runtime(environment, paths.v2_runtime_config_file)
    if runtime is None:
        raise ValueError(
            "the recall diagnosis runs as a v2 job only: set HMREC_V2_THREADS, "
            "HMREC_V2_MACHINE_TYPE and HMREC_IMAGE_DIGEST (infra/operate.sh v2-submit)"
        )
    folders = load_v2_runtime_config(paths.v2_runtime_config_file).state_folders
    require_v2_state_root(paths.state_root, paths.project_root, False, folders)
    base = with_v2_runtime(load_base_config(paths.base_config_file), runtime)
    return V2Process(paths=paths, runtime=runtime, base=base)


def require_committed(stamp: RunStamp) -> None:
    """Fail on uncommitted code: a result must belong to one commit (AGENTS.md §3.4).

    Raises:
        RuntimeError: If the code differs from its commit.
    """
    if stamp.git_dirty:
        raise RuntimeError(
            f"the code differs from commit {stamp.git_commit}; commit first, then run"
        )


def new_run_id(part: str) -> str:
    """A run id from the part and the UTC time, e.g. "generate-20261202T101500Z"."""
    return f"{part}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def run_steps_in_processes(
    script: Path, run_id: str, folds: Sequence[str], steps: Sequence[str]
) -> bool:
    """Run every (fold, step) as `python script --one FOLD STEP --run-id RUN`, in order.

    A step whose record exists is skipped by the step process itself, so the same
    command resumes a run that stopped.

    Returns:
        True if every step ended without an error; False at the first that did not
        (nothing after it runs).
    """
    for fold in folds:
        for step in steps:
            command = [sys.executable, str(script), "--one", fold, step, "--run-id", run_id]
            LOGGER.info("%s %s: starting (%s)", fold, step, run_id)
            completed = subprocess.run(command, check=False)
            if completed.returncode != 0:
                LOGGER.error("%s %s: exit code %d; the run stops", fold, step, completed.returncode)
                return False
    return True
