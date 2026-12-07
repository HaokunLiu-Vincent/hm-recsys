"""The entry of v2 to the locked Ranker configuration of v1 (docs/proposal.md §7).

Why it exists (docs/decisions.md, 2026-12-01, the v2 runtime): a v2 job runs the
v1 configuration with the thread count of its machine. The two entries of v1
cannot serve it, and they are not changed:

    hmrec.ranker.locked.load_locked_ranker            strict: the runtime of the lock,
                                                      6 threads, the Homebrew libomp
    hmrec.ranker.platform_entry.load_locked_ranker_for_platform
                                                      a platform record of
                                                      configs/platforms/, 6 threads

What this entry takes and checks:

    the hyperparameters        from configs/locks/ranker.lock.yaml, built by the
                               strict entry's own function (locked_ranker_config)
    the configuration id       checked with the strict entry's own function
                               (check_lock_config_id)
    the referenced lock files  sha256 checked with the strict entry's own function
                               (check_referenced_locks)
    the LightGBM version       must equal the lock's: another version can grow
                               other trees from the same parameters, and the
                               configuration would no longer be the one of v1
    the thread count           from the v2 runtime (hmrec.v2_runtime), NOT the lock
    the OpenMP runtime         recorded as found, not compared with anything

It refuses any process that is not a v2 process, and any output location that
is not below the v2 state root of the tick: everything produced through it goes
to the v2 state and its tables ({state}/results/), never to a table of v1.
What it produces carries the runtime fields of the v2 runtime (machine type,
logical CPUs, thread count, image digest): the Ranker steps write them into the
model record, and every step writes them into its step.json.

Two modules import this one (tests/unit/test_ranker_v2_entry.py checks it): the
Ranker steps of the weekly pipeline (hmrec.weekly.ranker_steps, a tick:
load_locked_ranker_for_v2), and the unit time of stage 4 (hmrec.ranking.timing, a
batch job on its v2 state root: load_locked_ranker_for_v2_batch; the user's answer 3
of 2026-12-08). Both get the same configuration through the same checks. It is on
the LightGBM side and must not import torch.
"""

from dataclasses import dataclass
from pathlib import Path

from hmrec.config import BaseConfig, load_ranker_config
from hmrec.locks import RankerLock, load_ranker_lock
from hmrec.paths import PipelinePaths, ProjectPaths, RecallDiagnosisPaths, TickRootPaths
from hmrec.ranker.locked import (
    LockedRanker,
    check_lock_config_id,
    check_referenced_locks,
    locked_ranker_config,
    locked_tuned_params,
)
from hmrec.ranker.runtime import LightGBMRuntime
from hmrec.v2_runtime import V2Runtime, load_v2_runtime_config, require_v2_state_root


@dataclass(frozen=True)
class V2LockedRanker:
    """The locked Ranker configuration of v1 under the v2 runtime.

    Attributes:
        locked: The configuration. Its hyperparameters are the lock's; its
            num_threads is the v2 runtime's.
        lightgbm: The LightGBM version and OpenMP runtime of this process (recorded).
        runtime: The v2 runtime of this process.
    """

    locked: LockedRanker
    lightgbm: LightGBMRuntime
    runtime: V2Runtime


def require_lightgbm_version_of_lock(lock: RankerLock, lightgbm: LightGBMRuntime) -> None:
    """Fail unless this process runs the LightGBM version the lock records.

    Raises:
        ValueError: If the two versions differ.
    """
    if lightgbm.lightgbm_version != lock.runtime.lightgbm_version:
        raise ValueError(
            f"LightGBM {lightgbm.lightgbm_version} here, {lock.runtime.lightgbm_version} in "
            "configs/locks/ranker.lock.yaml: the same parameters can grow other trees"
        )


def require_v2_outputs(paths: ProjectPaths, output_paths: ProjectPaths) -> Path:
    """Fail unless everything is written below the v2 state root of the tick.

    Args:
        paths: The project paths of the tick (hmrec.paths.tick_root_paths).
        output_paths: Where the caller writes (the tick's PipelinePaths).

    Returns:
        The v2 state root.

    Raises:
        ValueError: If the tick has no state root from the environment, the
            state root is not a v2 state root, or the step would write its
            state or its result tables anywhere else.
    """
    if not isinstance(paths, TickRootPaths):
        raise ValueError(
            "a v2 run keeps its state in a v2 state root: set HMREC_PIPELINE_STATE_ROOT"
        )
    state_root = paths.state_root
    folders = load_v2_runtime_config(paths.v2_runtime_config_file).state_folders
    require_v2_state_root(state_root, paths.project_root, paths.calibration, folders)
    if not isinstance(output_paths, PipelinePaths):
        raise ValueError("the v2 entry serves the steps of a tick (a PipelinePaths) only")
    if output_paths.layout.root != state_root:
        raise ValueError(
            f"a v2 run writes its state only under {state_root}, got {output_paths.layout.root}"
        )
    results_root = output_paths.results_root
    if results_root != state_root and state_root not in results_root.parents:
        raise ValueError(
            f"a v2 run writes its result tables only under {state_root}, got {results_root}"
        )
    return state_root


def load_locked_ranker_for_v2(
    paths: ProjectPaths,
    base: BaseConfig,
    lightgbm: LightGBMRuntime,
    runtime: V2Runtime | None,
    output_paths: ProjectPaths,
) -> V2LockedRanker:
    """The locked Ranker configuration of v1 with the thread count of the v2 runtime.

    Args:
        paths: The project paths of the tick.
        base: configs/base.yaml as the tick runs it (hmrec.v2_runtime.with_v2_runtime):
            its num_threads must be the v2 runtime's.
        lightgbm: hmrec.ranker.runtime.read_lightgbm_runtime() of this process.
        runtime: The v2 runtime of this process; None is refused.
        output_paths: Where everything produced with this configuration is written.

    Returns:
        The configuration, the LightGBM runtime and the v2 runtime.

    Raises:
        ValueError: If this is not a v2 process; if `base` does not carry the v2
            thread count; if an output location is not below the v2 state root;
            if the lock's settings do not give its config_id; if a referenced
            lock file has another sha256; if the LightGBM version is not the lock's.
        FileNotFoundError: If the lock file or a referenced lock file is missing.
    """
    if runtime is None:
        raise ValueError("the v2 entry serves a v2 process only (HMREC_V2_THREADS is not set)")
    if base.num_threads != runtime.num_threads:
        raise ValueError(
            f"base.num_threads is {base.num_threads}, the v2 runtime gives "
            f"{runtime.num_threads}: build the base with hmrec.v2_runtime.with_v2_runtime"
        )
    require_v2_outputs(paths, output_paths)
    return locked_for_v2(paths, lightgbm, runtime)


def load_locked_ranker_for_v2_batch(
    paths: RecallDiagnosisPaths,
    base: BaseConfig,
    lightgbm: LightGBMRuntime,
    runtime: V2Runtime | None,
) -> V2LockedRanker:
    """The locked Ranker configuration of v1 for a v2 batch job (not a tick).

    The same configuration and checks as load_locked_ranker_for_v2; the job writes only
    below its own v2 state root (paths.state_root), which must be a v2 state root.

    Raises:
        ValueError: If this is not a v2 process, `base` does not carry the v2 thread count,
            the state root is not a v2 state root, or a check of the lock fails.
    """
    if runtime is None:
        raise ValueError("the v2 entry serves a v2 process only (HMREC_V2_THREADS is not set)")
    if base.num_threads != runtime.num_threads:
        raise ValueError(
            f"base.num_threads is {base.num_threads}, the v2 runtime gives "
            f"{runtime.num_threads}: build the base with hmrec.v2_runtime.with_v2_runtime"
        )
    folders = load_v2_runtime_config(paths.v2_runtime_config_file).state_folders
    require_v2_state_root(paths.state_root, paths.project_root, False, folders)
    return locked_for_v2(paths, lightgbm, runtime)


def locked_for_v2(
    paths: ProjectPaths, lightgbm: LightGBMRuntime, runtime: V2Runtime
) -> V2LockedRanker:
    """The lock's configuration with the v2 runtime's threads, after the strict entry's checks.

    Raises:
        ValueError: If the lock's settings do not give its config_id, a referenced lock file
            has another sha256, or the LightGBM version is not the lock's.
    """
    lock = load_ranker_lock(paths.ranker_lock_file)
    config = locked_ranker_config(lock, load_ranker_config(paths.ranker_config_file))
    # The strict entry's own checks, unchanged.
    check_lock_config_id(lock, config)
    check_referenced_locks(lock, paths)
    require_lightgbm_version_of_lock(lock, lightgbm)
    locked = LockedRanker(
        lock=lock,
        config=config,
        tuned=locked_tuned_params(lock),
        num_trees=lock.model.num_trees,
        histogram_mode=lock.model.histogram_mode,
        num_threads=runtime.num_threads,
        config_id=lock.selection.config_id,
    )
    return V2LockedRanker(locked=locked, lightgbm=lightgbm, runtime=runtime)
