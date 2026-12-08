"""Tests for hmrec.v2_runtime: the setting, its config file, and where a v2 state may lie.

The machine of the tests: 8 logical CPUs, 6 of them usable by the process, 31.5 GB
seen, no CPU quota. The machine of v2-s1-m0 (c4-highcpu-16): 16 logical CPUs, all
16 usable, a cgroup v2 quota of 13 CPUs, 31.34 GB seen. The config of the repository
plans two machine types (16 vCPUs, 32 GB, line 25 GB; 24 vCPUs, 48 GB, line 38 GB).

The tests that read THIS process run twice: as the process is, and as in a container
image (HMREC_IMAGE_GIT_COMMIT set), as tests/unit/test_weekly_v2_runtime.py does.
"""

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from hmrec.config import load_base_config
from hmrec.git_state import IMAGE_COMMIT_VARIABLE
from hmrec.run_manifest import IMAGE_DIGEST_VARIABLE as MANIFEST_DIGEST_VARIABLE
from hmrec.v2_runtime import (
    ALL_CPUS,
    CGROUP_ROOT,
    CUDA_DEVICE,
    DEFAULT_CONFIG_FILE,
    DEVICE_COLUMNS,
    DEVICE_VARIABLE,
    IMAGE_DIGEST_VARIABLE,
    MACHINE_TYPE_VARIABLE,
    NO_ACCELERATOR,
    NO_QUOTA,
    RUNTIME_COLUMNS,
    SOURCE_AFFINITY,
    SOURCE_CGROUP_V1,
    SOURCE_CGROUP_V2,
    SOURCE_SETTING,
    THREADS_VARIABLE,
    Accelerator,
    CpuQuota,
    ProcessResources,
    ThreadCount,
    TorchBuild,
    default_thread_count,
    load_v2_runtime_config,
    parse_cgroup_v1_cpu_quota,
    parse_cgroup_v2_cpu_max,
    parse_v2_runtime_config,
    read_cpu_quota,
    read_process_resources,
    read_torch_build,
    read_v2_runtime,
    require_v2_state_root,
    resolve_thread_setting,
    runtime_from,
    torch_cuda_version,
    with_v2_runtime,
)

REPO = Path(__file__).resolve().parents[2]
DIGEST = "sha256:" + "ab" * 32
RESOURCES = ProcessResources(logical_cpus=8, usable_cpus=6, cpu_quota=None, memory_total_gb=31.5)
C4_QUOTA = CpuQuota(cpus=13.0, source=SOURCE_CGROUP_V2)
C4_RESOURCES = ProcessResources(
    logical_cpus=16, usable_cpus=16, cpu_quota=C4_QUOTA, memory_total_gb=31.34
)
CONFIG = load_v2_runtime_config(DEFAULT_CONFIG_FILE)
FOLDERS = CONFIG.state_folders
# The commit an image of the simulated run would carry (any full hash will do).
SIMULATED_IMAGE_COMMIT = "0" * 40


@pytest.fixture(params=["this process", "as in an image"])
def process_kind(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run a test as this process is, and once more as in a container image."""
    if request.param == "as in an image":
        monkeypatch.setenv(IMAGE_COMMIT_VARIABLE, SIMULATED_IMAGE_COMMIT)
    return str(request.param)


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


def test_the_repository_config_plans_three_machine_types_with_a_line_below_their_memory() -> None:
    machines = CONFIG.machine_types
    assert sorted(machines) == ["c4-highcpu-16", "c4-highcpu-24", "n1-standard-8"]
    assert (machines["c4-highcpu-16"].vcpus, machines["c4-highcpu-16"].memory_gb) == (16, 32.0)
    assert (machines["c4-highcpu-24"].vcpus, machines["c4-highcpu-24"].memory_gb) == (24, 48.0)
    assert (machines["n1-standard-8"].vcpus, machines["n1-standard-8"].memory_gb) == (8, 30.0)
    # About 80% of the memory, rounded down to a whole GB: 0.8 x 32 = 25.6, 0.8 x 48 = 38.4,
    # 0.8 x 30 = 24.0.
    assert machines["c4-highcpu-16"].memory_limit_gb == 25.0
    assert machines["c4-highcpu-24"].memory_limit_gb == 38.0
    assert machines["n1-standard-8"].memory_limit_gb == 24.0
    # The region's quotas (the user's decision 2 of 2026-12-02): 48 C4 CPUs, 2 T4 GPUs; the
    # T4 quota raised to 4 on 2026-12-08, and the GPU profile's limit with it in v2-s4-m2 (the
    # user's approval of 2026-12-09).
    assert [machines[name].max_parallel_jobs for name in sorted(machines)] == [3, 2, 4]
    # The GPU profile carries one T4; the C4 machine types carry none.
    assert machines["n1-standard-8"].accelerator == Accelerator("NVIDIA_TESLA_T4", 1, 16.0)
    assert machines["c4-highcpu-16"].accelerator is None
    assert FOLDERS == ("states", "scratch")
    # The threshold of docs/v1/mlops.md 8.3.
    assert CONFIG.max_relative_difference == 0.01


def test_the_config_refuses_a_line_at_or_above_the_machines_memory() -> None:
    raw: dict[str, Any] = {
        "machine_types": {
            "m": {"vcpus": 4, "memory_gb": 16, "memory_limit_gb": 16, "max_parallel_jobs": 1}
        },
        "state_folders": ["states"],
        "sanity_check": {"max_relative_difference": 0.01},
    }
    with pytest.raises(ValueError, match="must be below"):
        parse_v2_runtime_config(raw)
    raw["state_folders"] = ["a/b"]
    machine: dict[str, Any] = {
        "vcpus": 4,
        "memory_gb": 16,
        "memory_limit_gb": 12,
        "max_parallel_jobs": 1,
    }
    raw["machine_types"] = {"m": machine}
    with pytest.raises(ValueError, match="plain folder names"):
        parse_v2_runtime_config(raw)
    raw["state_folders"] = ["states"]
    machine["accelerator"] = {"type": "NVIDIA_TESLA_T4", "count": 1}
    with pytest.raises(ValueError, match="memory_gb"):
        parse_v2_runtime_config(raw)


# ---------------------------------------------------------------- the setting


def test_without_the_setting_there_is_no_v2_runtime_and_no_file_is_read(tmp_path: Path) -> None:
    missing = tmp_path / "no such file.yaml"
    assert read_v2_runtime({}, missing) is None
    assert read_v2_runtime({IMAGE_DIGEST_VARIABLE: DIGEST}, missing) is None
    assert runtime_from({}, CONFIG, RESOURCES) is None


def test_a_number_resolves_against_the_usable_cpus_and_overrides_the_default() -> None:
    assert resolve_thread_setting("4", RESOURCES) == ThreadCount(4, SOURCE_SETTING)
    assert resolve_thread_setting("6", RESOURCES) == ThreadCount(6, SOURCE_SETTING)
    # Without a quota, "all" is the CPUs the process may use (its affinity mask).
    assert resolve_thread_setting(ALL_CPUS, RESOURCES) == ThreadCount(6, SOURCE_AFFINITY)
    for bad in ("0", "-2", "4.5", "half", ""):
        with pytest.raises(ValueError, match="positive number"):
            resolve_thread_setting(bad, RESOURCES)
    with pytest.raises(ValueError, match="more threads than the 6 CPUs"):
        resolve_thread_setting("7", RESOURCES)
    # On the machine of v2-s1-m0 "all" is the quota, 13; a number overrides it, also above
    # the quota (the benchmark ran 16 threads on a quota of 13), up to the affinity mask.
    assert resolve_thread_setting(ALL_CPUS, C4_RESOURCES) == ThreadCount(13, SOURCE_CGROUP_V2)
    assert resolve_thread_setting("16", C4_RESOURCES) == ThreadCount(16, SOURCE_SETTING)
    assert resolve_thread_setting("8", C4_RESOURCES) == ThreadCount(8, SOURCE_SETTING)
    with pytest.raises(ValueError, match="more threads than the 16 CPUs"):
        resolve_thread_setting("17", C4_RESOURCES)


def _with_quota(cpus: float, source: str = SOURCE_CGROUP_V2) -> ProcessResources:
    """The machine of v2-s1-m0 (16 CPUs in the affinity mask) with another quota."""
    return ProcessResources(16, 16, CpuQuota(cpus, source), 31.34)


def test_the_default_is_the_floor_of_the_quota_or_the_affinity_mask() -> None:
    assert default_thread_count(C4_RESOURCES) == ThreadCount(13, SOURCE_CGROUP_V2)
    # The floor: 13.5 CPUs of time per period give 13 threads; 1.0 gives 1.
    assert default_thread_count(_with_quota(13.5)) == ThreadCount(13, SOURCE_CGROUP_V2)
    assert default_thread_count(_with_quota(1.0)) == ThreadCount(1, SOURCE_CGROUP_V2)
    assert default_thread_count(_with_quota(6.0, SOURCE_CGROUP_V1)) == ThreadCount(
        6, SOURCE_CGROUP_V1
    )
    # A quota at the mask gives the quota; above it, the process runs on no more CPUs
    # than the mask holds, so the mask gives the count and the source says so.
    assert default_thread_count(_with_quota(16.0)) == ThreadCount(16, SOURCE_CGROUP_V2)
    assert default_thread_count(_with_quota(20.0)) == ThreadCount(16, SOURCE_AFFINITY)
    # No quota: the affinity mask.
    assert default_thread_count(RESOURCES) == ThreadCount(6, SOURCE_AFFINITY)
    # Below one CPU no thread count fits: the job must give a number.
    with pytest.raises(ValueError, match="below one CPU: set HMREC_V2_THREADS"):
        default_thread_count(_with_quota(0.5))
    assert resolve_thread_setting("1", _with_quota(0.5)) == ThreadCount(1, SOURCE_SETTING)


def test_the_runtime_holds_the_machine_the_process_and_the_settings() -> None:
    runtime = runtime_from(_environment("4"), CONFIG, RESOURCES)
    assert runtime is not None
    assert (runtime.machine_type, runtime.machine_vcpus, runtime.machine_memory_gb) == (
        "c4-highcpu-16",
        16,
        32.0,
    )
    assert (runtime.logical_cpus, runtime.usable_cpus, runtime.memory_total_gb) == (8, 6, 31.5)
    assert runtime.cpu_quota is None
    assert (runtime.thread_setting, runtime.num_threads) == ("4", 4)
    assert runtime.thread_source == SOURCE_SETTING
    assert runtime.memory_limit_gb == 25.0 and runtime.image_digest == DIGEST
    columns = runtime.columns()
    assert tuple(columns) == RUNTIME_COLUMNS
    assert columns["num_threads"] == "4" and columns["machine_type"] == "c4-highcpu-16"
    assert columns["thread_source"] == "HMREC_V2_THREADS" and columns["cpu_quota"] == NO_QUOTA
    every = runtime_from(_environment(ALL_CPUS, "c4-highcpu-24"), CONFIG, RESOURCES)
    assert every is not None
    assert (every.thread_setting, every.num_threads, every.memory_limit_gb) == ("all", 6, 38.0)
    assert every.thread_source == SOURCE_AFFINITY


def test_the_runtime_of_the_c4_machine_records_its_quota_and_the_source_of_its_count() -> None:
    default = runtime_from(_environment(ALL_CPUS), CONFIG, C4_RESOURCES)
    assert default is not None
    assert (default.usable_cpus, default.cpu_quota, default.num_threads) == (16, 13.0, 13)
    columns = default.columns()
    assert (columns["cpu_quota"], columns["thread_setting"], columns["num_threads"]) == (
        "13.0",
        "all",
        "13",
    )
    assert columns["thread_source"] == "cgroup v2 cpu.max"
    override = runtime_from(_environment("16"), CONFIG, C4_RESOURCES)
    assert override is not None
    assert (override.num_threads, override.thread_source, override.cpu_quota) == (
        16,
        SOURCE_SETTING,
        13.0,
    )


# ---------------------------------------------------------------- the CPU quota


def test_the_cgroup_files_are_parsed() -> None:
    # cgroup v2: "<quota> <period>" in microseconds; "max" is no quota.
    assert parse_cgroup_v2_cpu_max("1300000 100000\n") == 13.0
    assert parse_cgroup_v2_cpu_max("150000 100000") == 1.5
    assert parse_cgroup_v2_cpu_max("max 100000\n") is None
    for bad in ("1300000", "max", "13 0", "0 100000", "-1 100000", "a b", ""):
        with pytest.raises(ValueError, match="cpu.max"):
            parse_cgroup_v2_cpu_max(bad)
    # cgroup v1: two files; a quota of -1 is no quota.
    assert parse_cgroup_v1_cpu_quota("1300000\n", "100000\n") == 13.0
    assert parse_cgroup_v1_cpu_quota("600000", "100000") == 6.0
    assert parse_cgroup_v1_cpu_quota("-1\n", "100000\n") is None
    for quota, period in (("max", "100000"), ("1.5", "1"), ("0", "100000"), ("100", "0")):
        with pytest.raises(ValueError, match="cpu.cfs_"):
            parse_cgroup_v1_cpu_quota(quota, period)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_the_quota_is_read_from_cgroup_v2_first_and_from_cgroup_v1_otherwise(
    tmp_path: Path,
) -> None:
    # Nothing mounted (the laptop): no quota.
    assert read_cpu_quota(tmp_path / "none") is None
    # cgroup v1 only, in cpu/ (as docker on a cgroup v1 host mounts it).
    v1 = tmp_path / "v1"
    _write(v1 / "cpu" / "cpu.cfs_quota_us", "1300000\n")
    _write(v1 / "cpu" / "cpu.cfs_period_us", "100000\n")
    assert read_cpu_quota(v1) == CpuQuota(13.0, SOURCE_CGROUP_V1)
    # cgroup v1 in cpu,cpuacct/ only; and -1 there is no quota.
    joined = tmp_path / "joined"
    _write(joined / "cpu,cpuacct" / "cpu.cfs_quota_us", "-1\n")
    _write(joined / "cpu,cpuacct" / "cpu.cfs_period_us", "100000\n")
    assert read_cpu_quota(joined) is None
    # cgroup v2 decides when its file exists, also when it says "max" and v1 files exist.
    _write(v1 / "cpu.max", "max 100000\n")
    assert read_cpu_quota(v1) is None
    _write(v1 / "cpu.max", "600000 100000\n")
    assert read_cpu_quota(v1) == CpuQuota(6.0, SOURCE_CGROUP_V2)
    # A malformed file stops the process: a thread count is never guessed.
    _write(v1 / "cpu.max", "six\n")
    with pytest.raises(ValueError, match="cpu.max"):
        read_cpu_quota(v1)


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


def test_this_process_is_read_from_the_operating_system(process_kind: str) -> None:
    resources = read_process_resources()
    assert 1 <= resources.usable_cpus <= resources.logical_cpus
    assert resources.memory_total_gb > 0.5
    runtime = read_v2_runtime(_environment(ALL_CPUS))
    assert runtime is not None
    if sys.platform == "darwin":
        # The laptop has no cgroup files: no quota, and "all" is every CPU.
        assert not CGROUP_ROOT.exists() and resources.cpu_quota is None
        assert (runtime.num_threads, runtime.thread_source) == (
            resources.usable_cpus,
            SOURCE_AFFINITY,
        )
        assert runtime.columns()["cpu_quota"] == NO_QUOTA
    else:
        # A Linux container: the quota its cgroup gives (CI starts the image without one,
        # `make image-test` with the IMAGE_RUN_FLAGS given), or the affinity mask.
        quota = read_cpu_quota()
        assert resources.cpu_quota == quota
        if quota is None or math.floor(quota.cpus) > resources.usable_cpus:
            expected = ThreadCount(resources.usable_cpus, SOURCE_AFFINITY)
        else:
            expected = ThreadCount(math.floor(quota.cpus), quota.source)
        assert ThreadCount(runtime.num_threads, runtime.thread_source) == expected
    # A number is taken as it is, whatever the quota.
    one = read_v2_runtime(_environment("1"))
    assert one is not None and (one.num_threads, one.thread_source) == (1, SOURCE_SETTING)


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


# ---------------------------------------------------------------- the device (v2-s1-m2)

CPU_BUILD = TorchBuild(version="2.15.0+cpu", cuda=None)
CUDA_BUILD = TorchBuild(version="2.15.0+cu132", cuda="13.2")
GPU_RESOURCES = ProcessResources(
    logical_cpus=8, usable_cpus=8, cpu_quota=None, memory_total_gb=29.4
)


def test_without_the_device_setting_a_v2_process_runs_on_the_cpu() -> None:
    runtime = runtime_from(_environment("4"), CONFIG, RESOURCES, CPU_BUILD)
    assert runtime is not None
    assert runtime.device_columns() == {
        "device": "cpu",
        "accelerator": NO_ACCELERATOR,
        "accelerator_count": "0",
        "torch_build": "2.15.0+cpu",
        "cuda_version": "none",
    }
    # The weekly pipeline's records keep exactly the columns they had (its v2_runtime.csv);
    # the device columns are a separate set.
    assert RUNTIME_COLUMNS == (
        "machine_type",
        "machine_vcpus",
        "machine_memory_gb",
        "logical_cpus",
        "usable_cpus",
        "cpu_quota",
        "memory_total_gb",
        "thread_setting",
        "num_threads",
        "thread_source",
        "memory_limit_gb",
        "image_digest",
    )
    assert not set(DEVICE_COLUMNS) & set(RUNTIME_COLUMNS)
    assert tuple(runtime.device_columns()) == DEVICE_COLUMNS


def test_a_gpu_job_runs_cuda_on_the_gpu_profile_with_a_cuda_build() -> None:
    environment = {**_environment(ALL_CPUS, "n1-standard-8"), DEVICE_VARIABLE: CUDA_DEVICE}
    runtime = runtime_from(environment, CONFIG, GPU_RESOURCES, CUDA_BUILD)
    assert runtime is not None
    assert (runtime.device, runtime.accelerator, runtime.accelerator_count) == (
        "cuda",
        "NVIDIA_TESLA_T4",
        1,
    )
    assert (runtime.torch_build, runtime.cuda_version) == ("2.15.0+cu132", "13.2")
    # The memory line of the GPU profile replaces the line of configs/base.yaml as for C4.
    assert runtime.memory_limit_gb == 24.0 and runtime.num_threads == 8


def test_the_device_must_match_the_machine_type_and_the_torch_build() -> None:
    gpu = _environment("8", "n1-standard-8")
    with pytest.raises(ValueError, match="sets HMREC_V2_DEVICE=cuda"):
        runtime_from(gpu, CONFIG, GPU_RESOURCES, CUDA_BUILD)
    with pytest.raises(ValueError, match="has no accelerator"):
        runtime_from({**_environment("4"), DEVICE_VARIABLE: "cuda"}, CONFIG, RESOURCES, CUDA_BUILD)
    with pytest.raises(ValueError, match="runs the GPU image"):
        runtime_from({**gpu, DEVICE_VARIABLE: "cuda"}, CONFIG, GPU_RESOURCES, CPU_BUILD)
    with pytest.raises(ValueError, match="must be one of"):
        runtime_from({**_environment("4"), DEVICE_VARIABLE: "mps"}, CONFIG, RESOURCES, CPU_BUILD)


def test_the_cuda_version_of_a_torch_build_is_read_from_its_version_file() -> None:
    assert (
        torch_cuda_version("__version__ = '2.15.0+cu132'\ncuda: Optional[str] = '13.2'\n") == "13.2"
    )
    assert torch_cuda_version("debug = False\ncuda: Optional[str] = None\nhip = None\n") is None
    assert torch_cuda_version('cuda = "12.4"\n') == "12.4"
    with pytest.raises(ValueError, match="no line"):
        torch_cuda_version("__version__ = '2.15.0'\n")
    # This environment's own build, without importing torch: the laptop and the pipeline
    # image have a CPU build; a CUDA build would carry "+cu" in its version.
    build = read_torch_build()
    assert build.version.startswith("2.15.0")
    assert (build.cuda is None) == ("+cu" not in build.version)
