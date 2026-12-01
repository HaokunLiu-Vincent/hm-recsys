"""Tests for hmrec.v2_runtime: the setting, its config file, and where a v2 state may lie.

The machine of the tests: 8 logical CPUs, 6 of them usable by the process, 31.5 GB
seen. The config of the repository plans two machine types (16 vCPUs, 32 GB, line
25 GB; 24 vCPUs, 48 GB, line 38 GB).
"""

import subprocess
import sys
from pathlib import Path

import pytest

from hmrec.config import load_base_config
from hmrec.run_manifest import IMAGE_DIGEST_VARIABLE as MANIFEST_DIGEST_VARIABLE
from hmrec.v2_runtime import (
    ALL_CPUS,
    DEFAULT_CONFIG_FILE,
    IMAGE_DIGEST_VARIABLE,
    MACHINE_TYPE_VARIABLE,
    RUNTIME_COLUMNS,
    THREADS_VARIABLE,
    ProcessResources,
    load_v2_runtime_config,
    parse_v2_runtime_config,
    read_process_resources,
    read_v2_runtime,
    require_v2_state_root,
    resolve_thread_setting,
    runtime_from,
    with_v2_runtime,
)

REPO = Path(__file__).resolve().parents[2]
DIGEST = "sha256:" + "ab" * 32
RESOURCES = ProcessResources(logical_cpus=8, usable_cpus=6, memory_total_gb=31.5)
CONFIG = load_v2_runtime_config(DEFAULT_CONFIG_FILE)
FOLDERS = CONFIG.state_folders


def _environment(threads: str = "4", machine: str = "c4-highcpu-16") -> dict[str, str]:
    return {
        THREADS_VARIABLE: threads,
        MACHINE_TYPE_VARIABLE: machine,
        IMAGE_DIGEST_VARIABLE: DIGEST,
    }


def test_importing_the_module_loads_no_dataframe_or_model_library() -> None:
    # hmrec.threads imports it before polars is imported; a fresh interpreter is needed,
    # because this test process has polars already.
    code = (
        "import sys, hmrec.v2_runtime; "
        "sys.exit(1 if {'polars', 'torch', 'lightgbm'} & set(sys.modules) else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_the_digest_variable_is_the_one_of_the_run_manifest() -> None:
    assert IMAGE_DIGEST_VARIABLE == MANIFEST_DIGEST_VARIABLE


def test_the_repository_config_plans_two_machine_types_with_a_line_below_their_memory() -> None:
    machines = CONFIG.machine_types
    assert sorted(machines) == ["c4-highcpu-16", "c4-highcpu-24"]
    assert (machines["c4-highcpu-16"].vcpus, machines["c4-highcpu-16"].memory_gb) == (16, 32.0)
    assert (machines["c4-highcpu-24"].vcpus, machines["c4-highcpu-24"].memory_gb) == (24, 48.0)
    # About 80% of the memory, rounded down to a whole GB: 0.8 x 32 = 25.6, 0.8 x 48 = 38.4.
    assert machines["c4-highcpu-16"].memory_limit_gb == 25.0
    assert machines["c4-highcpu-24"].memory_limit_gb == 38.0
    assert FOLDERS == ("states", "scratch")
    # The threshold of docs/v1/mlops.md 8.3.
    assert CONFIG.max_relative_difference == 0.01


def test_the_config_refuses_a_line_at_or_above_the_machines_memory() -> None:
    raw = {
        "machine_types": {"m": {"vcpus": 4, "memory_gb": 16, "memory_limit_gb": 16}},
        "state_folders": ["states"],
        "sanity_check": {"max_relative_difference": 0.01},
    }
    with pytest.raises(ValueError, match="must be below"):
        parse_v2_runtime_config(raw)
    raw["state_folders"] = ["a/b"]
    raw["machine_types"] = {"m": {"vcpus": 4, "memory_gb": 16, "memory_limit_gb": 12}}
    with pytest.raises(ValueError, match="plain folder names"):
        parse_v2_runtime_config(raw)


# ---------------------------------------------------------------- the setting


def test_without_the_setting_there_is_no_v2_runtime_and_no_file_is_read(tmp_path: Path) -> None:
    missing = tmp_path / "no such file.yaml"
    assert read_v2_runtime({}, missing) is None
    assert read_v2_runtime({IMAGE_DIGEST_VARIABLE: DIGEST}, missing) is None
    assert runtime_from({}, CONFIG, RESOURCES) is None


def test_a_number_and_all_resolve_against_the_usable_cpus() -> None:
    assert resolve_thread_setting("4", usable_cpus=6) == 4
    assert resolve_thread_setting("6", usable_cpus=6) == 6
    # "all" is the CPUs the process may use (its affinity mask), not the machine's.
    assert resolve_thread_setting(ALL_CPUS, usable_cpus=6) == 6
    for bad in ("0", "-2", "4.5", "half", ""):
        with pytest.raises(ValueError, match="positive number"):
            resolve_thread_setting(bad, usable_cpus=6)
    with pytest.raises(ValueError, match="more threads than the 6 CPUs"):
        resolve_thread_setting("7", usable_cpus=6)


def test_the_runtime_holds_the_machine_the_process_and_the_settings() -> None:
    runtime = runtime_from(_environment("4"), CONFIG, RESOURCES)
    assert runtime is not None
    assert (runtime.machine_type, runtime.machine_vcpus, runtime.machine_memory_gb) == (
        "c4-highcpu-16",
        16,
        32.0,
    )
    assert (runtime.logical_cpus, runtime.usable_cpus, runtime.memory_total_gb) == (8, 6, 31.5)
    assert (runtime.thread_setting, runtime.num_threads) == ("4", 4)
    assert runtime.memory_limit_gb == 25.0 and runtime.image_digest == DIGEST
    columns = runtime.columns()
    assert tuple(columns) == RUNTIME_COLUMNS
    assert columns["num_threads"] == "4" and columns["machine_type"] == "c4-highcpu-16"
    every = runtime_from(_environment(ALL_CPUS, "c4-highcpu-24"), CONFIG, RESOURCES)
    assert every is not None
    assert (every.thread_setting, every.num_threads, every.memory_limit_gb) == ("all", 6, 38.0)


def test_a_partial_or_malformed_setting_is_refused() -> None:
    with pytest.raises(ValueError, match="HMREC_V2_THREADS is not"):
        runtime_from({MACHINE_TYPE_VARIABLE: "c4-highcpu-16"}, CONFIG, RESOURCES)
    with pytest.raises(ValueError, match="needs one of"):
        runtime_from(_environment(machine=""), CONFIG, RESOURCES)
    with pytest.raises(ValueError, match="needs one of"):
        runtime_from(_environment(machine="n2-standard-8"), CONFIG, RESOURCES)
    no_digest = _environment()
    del no_digest[IMAGE_DIGEST_VARIABLE]
    with pytest.raises(ValueError, match="records its image"):
        runtime_from(no_digest, CONFIG, RESOURCES)
    with pytest.raises(ValueError, match="records its image"):
        runtime_from({**_environment(), IMAGE_DIGEST_VARIABLE: "latest"}, CONFIG, RESOURCES)


def test_this_process_is_read_from_the_operating_system() -> None:
    resources = read_process_resources()
    assert 1 <= resources.usable_cpus <= resources.logical_cpus
    assert resources.memory_total_gb > 0.5
    runtime = read_v2_runtime(_environment(ALL_CPUS))
    assert runtime is not None and runtime.num_threads == resources.usable_cpus


# ---------------------------------------------------------------- applying it


def test_only_the_thread_count_and_the_memory_line_change() -> None:
    base = load_base_config(REPO / "configs" / "base.yaml")
    runtime = runtime_from(_environment("4"), CONFIG, RESOURCES)
    assert runtime is not None
    changed = with_v2_runtime(base, runtime)
    assert (base.num_threads, base.memory.limit_gb) == (6, 12.0)
    assert (changed.num_threads, changed.memory.limit_gb) == (4, 25.0)
    # Everything else is configs/base.yaml as it is (chunk sizes change no result).
    assert changed.chunking == base.chunking and changed.seed == base.seed
    assert changed.paths == base.paths
    assert changed.memory.sample_interval_seconds == base.memory.sample_interval_seconds


def test_a_v2_state_root_lies_directly_in_a_state_folder_outside_the_repository(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    bucket = tmp_path / "gcs" / "v2-bucket"
    for folder in FOLDERS:
        require_v2_state_root(bucket / folder / "bench-16", repo, False, FOLDERS)
    refused = {
        "outside the repository": repo / "artifacts" / "states" / "x",
        "directly inside one of": bucket / "pipeline",
        "absolute path": Path("states/x"),
    }
    for message, state in refused.items():
        with pytest.raises(ValueError, match=message):
            require_v2_state_root(state, repo, False, FOLDERS)
    # The state of stage 3 as the M13 job mounted it.
    with pytest.raises(ValueError, match="directly inside one of"):
        require_v2_state_root(Path("/mnt/hmrec/pipeline"), repo, False, FOLDERS)
    with pytest.raises(ValueError, match="calibration tick"):
        require_v2_state_root(bucket / "states" / "x", repo, True, FOLDERS)
