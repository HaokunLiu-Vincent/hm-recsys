"""Tests for hmrec.ranker.v2_entry: the entry of v2 to the locked Ranker configuration of v1.

As in test_ranker_platform_entry.py, the real configs/ folder is copied to a
temporary folder (the "repository" of the test) and one thing is changed at a
time. The v2 state root lies outside that folder, in {tmp}/gcs/v2-bucket/states/.
The runtime is passed in, so every branch is tested on every platform.
"""

import shutil
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from hmrec.config import BaseConfig, load_base_config, load_yaml
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    ProjectPaths,
    StateLayout,
    build_paths,
    pipeline_paths,
    recall_diagnosis_paths,
    tick_root_paths,
)
from hmrec.ranker.locked import load_locked_ranker
from hmrec.ranker.platform_entry import (
    MODE_ACCEPTED,
    PlatformNotAccepted,
    load_locked_ranker_for_platform,
)
from hmrec.ranker.runtime import LightGBMRuntime
from hmrec.ranker.v2_entry import (
    load_locked_ranker_for_v2,
    load_locked_ranker_for_v2_batch,
    require_v2_outputs,
)
from hmrec.v2_runtime import ProcessResources, V2Runtime, load_v2_runtime_config, runtime_from

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
V1_ANCHOR = date(2020, 7, 29)
# What read_lightgbm_runtime gives on x86-64 Cloud Run (configs/platforms/linux-amd64.yaml).
AMD64_RUNTIME = LightGBMRuntime(
    lightgbm_version="4.7.0",
    libomp_path="/usr/lib/x86_64-linux-gnu/libgomp.so.1.0.0",
    libomp_version="libgomp1 14.2.0-19",
)
# The runtime the V phase ran with on the laptop (every row of results/v_phase.csv).
LAPTOP_RUNTIME = LightGBMRuntime(
    lightgbm_version="4.7.0",
    libomp_path="/opt/homebrew/Cellar/libomp/22.1.4/lib/libomp.dylib",
    libomp_version="22.1.4",
)
RESOURCES = ProcessResources(logical_cpus=16, usable_cpus=16, cpu_quota=None, memory_total_gb=31.3)


def _runtime(threads: str = "16") -> V2Runtime:
    environment = {
        "HMREC_V2_THREADS": threads,
        "HMREC_V2_MACHINE_TYPE": "c4-highcpu-16",
        "HMREC_IMAGE_DIGEST": "sha256:" + "ef" * 32,
    }
    runtime = runtime_from(environment, load_v2_runtime_config(), RESOURCES)
    assert runtime is not None
    return runtime


def _workspace(root: Path) -> tuple[ProjectPaths, BaseConfig]:
    """A copy of configs/ under {root}/repo; its project paths and configs/base.yaml."""
    shutil.copytree(REPO / "configs", root / "repo" / "configs")
    base = load_base_config(root / "repo" / "configs" / "base.yaml")
    return build_paths(base, root / "repo"), base


def _tick(paths: ProjectPaths, state_root: Path) -> tuple[ProjectPaths, ProjectPaths]:
    """The tick's paths with a state root from the environment, and the view of its steps."""
    tick_paths = tick_root_paths(
        paths, {PIPELINE_STATE_ROOT_VARIABLE: str(state_root)}, calibration=False
    )
    layout = StateLayout(tick_paths.pipeline_state_dir)
    view = pipeline_paths(tick_paths, layout, V1_ANCHOR, (("V1", V1_ANCHOR),), None)
    return tick_paths, view


def _rewrite(path: Path, section: str, key: str, value: Any) -> None:
    """Set raw[section][key] = value in a YAML file of the copy."""
    raw = load_yaml(path)
    raw[section][key] = value
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")


def test_the_hyperparameters_are_the_locks_and_the_threads_the_runtimes(tmp_path: Path) -> None:
    paths, base = _workspace(tmp_path)
    tick_paths, view = _tick(paths, tmp_path / "gcs" / "v2-bucket" / "states" / "bench-16")
    runtime = _runtime("16")
    v2_base = replace(base, num_threads=16)
    entered = load_locked_ranker_for_v2(tick_paths, v2_base, AMD64_RUNTIME, runtime, view)
    strict = load_locked_ranker(paths, base, LAPTOP_RUNTIME)
    # Every value is the one the strict entry returns on the laptop, except the threads.
    assert entered.locked == replace(strict, num_threads=16)
    assert entered.locked.config_id == "ca1a3cdfce49"
    assert entered.locked.config == strict.config
    # The OpenMP runtime is recorded as found; the v2 runtime is carried along.
    assert entered.lightgbm == AMD64_RUNTIME and entered.runtime == runtime


def test_it_refuses_a_process_that_is_not_a_v2_process_or_not_set_up_as_one(
    tmp_path: Path,
) -> None:
    paths, base = _workspace(tmp_path)
    tick_paths, view = _tick(paths, tmp_path / "gcs" / "v2-bucket" / "states" / "bench-16")
    with pytest.raises(ValueError, match="serves a v2 process only"):
        load_locked_ranker_for_v2(tick_paths, base, AMD64_RUNTIME, None, view)
    # base.yaml as it is (6 threads) with a runtime of 16: the base was not adapted.
    with pytest.raises(ValueError, match="base.num_threads is 6, the v2 runtime gives 16"):
        load_locked_ranker_for_v2(tick_paths, base, AMD64_RUNTIME, _runtime("16"), view)


def test_it_refuses_every_output_location_that_is_not_below_a_v2_state_root(
    tmp_path: Path,
) -> None:
    paths, base = _workspace(tmp_path)
    runtime = _runtime("8")
    v2_base = replace(base, num_threads=8)
    bucket = tmp_path / "gcs" / "v2-bucket"
    # No state root in the environment: the state of stage 3 in the repository.
    plain_view = pipeline_paths(
        paths, StateLayout(paths.pipeline_state_dir), V1_ANCHOR, (("V1", V1_ANCHOR),), None
    )
    with pytest.raises(ValueError, match="set HMREC_PIPELINE_STATE_ROOT"):
        load_locked_ranker_for_v2(paths, v2_base, AMD64_RUNTIME, runtime, plain_view)
    # A state root outside states/ and scratch/ (the state of stage 3 as M13 mounted it).
    tick_paths, view = _tick(paths, tmp_path / "mnt" / "hmrec" / "pipeline")
    with pytest.raises(ValueError, match="directly inside one of"):
        load_locked_ranker_for_v2(tick_paths, v2_base, AMD64_RUNTIME, runtime, view)
    # A v2 state root, but the step would write into another state.
    tick_paths, _ = _tick(paths, bucket / "states" / "bench-8")
    _, other_view = _tick(paths, bucket / "states" / "another")
    with pytest.raises(ValueError, match="writes its state only under"):
        load_locked_ranker_for_v2(tick_paths, v2_base, AMD64_RUNTIME, runtime, other_view)
    # Result tables of the repository (results/) instead of the state's own.
    tick_paths, view = _tick(paths, bucket / "states" / "bench-8")
    repository_tables = replace(view, results_root=paths.results_root)
    with pytest.raises(ValueError, match="result tables only under"):
        require_v2_outputs(tick_paths, repository_tables)
    # A calibration tick of stage 3.
    calibration = tick_root_paths(
        paths, {PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "states" / "x")}, calibration=True
    )
    with pytest.raises(ValueError, match="calibration tick"):
        require_v2_outputs(calibration, view)


def test_the_checks_of_the_strict_entry_still_hold(tmp_path: Path) -> None:
    paths, base = _workspace(tmp_path)
    tick_paths, view = _tick(paths, tmp_path / "gcs" / "v2-bucket" / "states" / "bench-16")
    runtime, v2_base = _runtime("16"), replace(base, num_threads=16)
    other_lightgbm = replace(AMD64_RUNTIME, lightgbm_version="4.6.0")
    with pytest.raises(ValueError, match="LightGBM 4.6.0 here, 4.7.0 in"):
        load_locked_ranker_for_v2(tick_paths, v2_base, other_lightgbm, runtime, view)
    # One byte more in a referenced lock file: its sha256 is no longer the recorded one.
    with paths.features_lock_file.open("a", encoding="utf-8") as lock_file:
        lock_file.write("\n")
    with pytest.raises(ValueError, match="sha256"):
        load_locked_ranker_for_v2(tick_paths, v2_base, AMD64_RUNTIME, runtime, view)
    shutil.copyfile(REPO / "configs" / "locks" / "features.lock.yaml", paths.features_lock_file)
    _rewrite(paths.ranker_lock_file, "model", "num_leaves", 63)
    with pytest.raises(ValueError, match="The locked settings were changed"):
        load_locked_ranker_for_v2(tick_paths, v2_base, AMD64_RUNTIME, runtime, view)


def test_the_entries_of_v1_still_refuse_a_thread_count_that_is_not_the_locks(
    tmp_path: Path,
) -> None:
    # The v2 entry is a new door; the two doors of v1 are unchanged.
    paths, base = _workspace(tmp_path)
    sixteen = replace(base, num_threads=16)
    with pytest.raises(ValueError, match="num_threads: 16 here, 6 in the lock"):
        load_locked_ranker(paths, sixteen, LAPTOP_RUNTIME)
    tick_paths, view = _tick(paths, tmp_path / "gcs" / "v2-bucket" / "states" / "bench-16")
    with pytest.raises(PlatformNotAccepted, match="num_threads: 16 here, 6 in the record"):
        load_locked_ranker_for_platform(
            tick_paths, sixteen, AMD64_RUNTIME, "linux", "x86_64", MODE_ACCEPTED, view
        )
    with pytest.raises(RuntimeError, match="runs on Linux only"):
        load_locked_ranker_for_platform(
            tick_paths, base, LAPTOP_RUNTIME, "darwin", "arm64", MODE_ACCEPTED, view
        )


def test_the_batch_entry_gives_the_same_configuration_below_a_v2_state_root(
    tmp_path: Path,
) -> None:
    # Stage 4's unit time (hmrec.ranking.timing) is a v2 batch job, not a tick.
    paths, base = _workspace(tmp_path)
    runtime = _runtime("16")
    v2_base = replace(base, num_threads=16)
    bucket = tmp_path / "gcs" / "v2-bucket"
    batch = recall_diagnosis_paths(paths, {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "states" / "s4m0-ranking"),
    })  # fmt: skip
    entered = load_locked_ranker_for_v2_batch(batch, v2_base, AMD64_RUNTIME, runtime)
    strict = load_locked_ranker(paths, base, LAPTOP_RUNTIME)
    assert entered.locked == replace(strict, num_threads=16)
    with pytest.raises(ValueError, match="serves a v2 process only"):
        load_locked_ranker_for_v2_batch(batch, v2_base, AMD64_RUNTIME, None)
    outside = replace(batch, state_root=bucket / "other" / "s4m0-ranking")
    with pytest.raises(ValueError):
        load_locked_ranker_for_v2_batch(outside, v2_base, AMD64_RUNTIME, runtime)


def test_only_the_weekly_ranker_steps_and_stage_4s_ranker_modules_import_the_v2_entry() -> None:
    from test_weekly_code_rules import imported_modules, uses

    # Stage 4: the unit time of v2-s4-m0 and the search of v2-s4-m1 (the user's approval of
    # 2026-12-08).
    allowed = {
        SRC / "weekly" / "ranker_steps.py",
        SRC / "ranking" / "timing.py",
        SRC / "ranking" / "lgb_search.py",
    }
    files = [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]
    for path in files:
        if path in allowed:
            continue
        assert not uses(imported_modules(path), "hmrec.ranker.v2_entry"), path
    for path in allowed:
        assert uses(imported_modules(path), "hmrec.ranker.v2_entry"), path
    entry = imported_modules(SRC / "ranker" / "v2_entry.py")
    for module in ("torch", "hmrec.recall", "hmrec.ranker.platform_entry", "hmrec.weekly"):
        assert not uses(entry, module), module
