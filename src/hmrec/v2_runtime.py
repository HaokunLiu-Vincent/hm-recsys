"""The runtime of v2: thread count, memory line and runtime record of a v2 job.

Why it exists (docs/proposal.md §7; docs/decisions.md, 2026-12-01): v2 jobs run on
cloud machines with more CPUs than the laptop. The 6 threads of configs/base.yaml
were a limit of the laptop, not a rule of v2, so a v2 job uses the CPUs of its
machine. Results differ slightly with the thread count, so every v2 run records
its machine type, its logical CPUs, its thread count and its image digest, and
v2 compares only runs of the same machine type and thread count.

Where the setting lives. The ENVIRONMENT of the process says that it is a v2
process and what it runs on; this module is the one place that reads it:

    HMREC_V2_THREADS        a positive number, or "all": the default count of
                            the process, the CPUs its container may use (see
                            below). A number overrides the default. Its
                            presence makes the process a v2 process.
    HMREC_V2_MACHINE_TYPE   the machine type the job was submitted on, e.g.
                            "c4-highcpu-16" (the process cannot ask for it).
    HMREC_IMAGE_DIGEST      the registry digest of the image (as in stage 3).
    HMREC_V2_DEVICE         "cpu" or "cuda" (v2-s1-m2): where the v2 code paths
                            that take a device run their torch work. Absent
                            means "cpu": nothing changes. A machine type with an
                            accelerator needs "cuda", and "cuda" needs one; the
                            weekly pipeline of the v1 configuration never reads
                            the device (docs/decisions.md, 2026-12-02, v2-s1-m2).

The numbers belong to configs/v2/runtime.yaml: the machine types, the memory
line of each, its accelerator, how many of its jobs may run at once, and the
folders a v2 state root may lie in. infra/operate.sh sets the variables when it
submits a v2 job.

The device is recorded with the accelerator of the machine type, the torch build
of the process (the version of the installed package, e.g. "2.15.0+cu132") and
the CUDA version of that build (None for a CPU build). Both are read from the
package's files, never by importing torch, so a LightGBM process can read them.
These four columns are DEVICE_COLUMNS, apart from RUNTIME_COLUMNS: the records of
the weekly pipeline keep the columns they have (its v2_runtime.csv), and the new
v2 records add DEVICE_COLUMNS.

The default thread count ("all"; docs/decisions.md, 2026-12-02, "the default
thread count is the container's CPU quota"): the floor of the container's CPU
quota, read from cgroup v2 (/sys/fs/cgroup/cpu.max) or, where that file does not
exist, from the cgroup v1 files (cpu.cfs_quota_us / cpu.cfs_period_us). Without
a quota it is the affinity count (the CPUs the process may run on). Measured in
v2-s1-m0: a c4-highcpu-16 job sees 16 CPUs in its affinity mask but has a quota
of 13 CPUs, so 16 threads there run on 13 CPUs of time. The record of every v2
run names where its count came from (thread_source) and the quota it found.

When HMREC_V2_THREADS is absent, read_v2_runtime returns None and every caller
behaves exactly as before: the thread count and the memory line of
configs/base.yaml, both entries to the locked Ranker unchanged.

Who applies the setting:

    Polars       hmrec.threads.configure_polars_threads (before polars is imported)
    torch        hmrec.weekly.recall_steps: torch.set_num_threads(context.base.num_threads)
    implicit     the R5 fit gets context.base.num_threads
    LightGBM     the Ranker steps train and score with context.base.num_threads,
                 through hmrec.ranker.v2_entry
    memory line  hmrec.weekly.context.finish_step: context.base.memory.limit_gb

hmrec.weekly.context builds context.base with with_v2_runtime, so the last four
read one value. The Linux settings of stage 3 stay as they are: one BLAS thread
of scipy during an R5 fit (hmrec.blas_threads) and the deterministic R6
fine-tune (hmrec.recall.twotower.fine_tune_runtime).

Bottom layer: this module imports only the standard library and hmrec.config
(standard library and yaml). It must stay free of polars, torch and lightgbm:
hmrec.threads imports it before polars is imported.
"""

import importlib.metadata
import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from hmrec.config import (
    BaseConfig,
    check_keys,
    get_float,
    get_int,
    get_mapping,
    get_str_list,
    load_yaml,
    require_positive,
)

THREADS_VARIABLE = "HMREC_V2_THREADS"
MACHINE_TYPE_VARIABLE = "HMREC_V2_MACHINE_TYPE"
# The same variable as hmrec.run_manifest.IMAGE_DIGEST_VARIABLE (a test compares the two).
# Not imported from there: that module loads more than this one may (see the docstring).
IMAGE_DIGEST_VARIABLE = "HMREC_IMAGE_DIGEST"
ALL_CPUS = "all"
IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
DEVICE_VARIABLE = "HMREC_V2_DEVICE"
# The job's milestone (v2-s5-m0): infra/operate.sh v2-submit sets it in every v2 job; the gate
# of stage 5's evaluation reads it (hmrec.final_test.gate) through read_v2_milestone.
MILESTONE_VARIABLE = "HMREC_V2_MILESTONE"
CPU_DEVICE = "cpu"
CUDA_DEVICE = "cuda"
DEVICES = (CPU_DEVICE, CUDA_DEVICE)
# The text of the accelerator column on a machine type without one, and of a torch build
# that is not installed or has no CUDA.
NO_ACCELERATOR = "none"
NOT_INSTALLED = "not installed"
NO_CUDA = "none"
# torch/version.py holds e.g. `cuda: Optional[str] = '13.2'` (or `= None` for a CPU build).
TORCH_CUDA_LINE = re.compile(r"^cuda\b[^=\n]*=\s*(?:'([^']*)'|\"([^\"]*)\"|None)", re.MULTILINE)
BYTES_PER_GB = 1024**3

# src/hmrec/v2_runtime.py -> parents[2] = repository root. Built by hand, like
# hmrec.threads.DEFAULT_BASE_CONFIG_FILE, because hmrec.threads uses it before polars is
# imported. Everything else takes the file from hmrec.paths (v2_runtime_config_file).
DEFAULT_CONFIG_FILE = Path(__file__).resolve().parents[2] / "configs" / "v2" / "runtime.yaml"

# The cgroup files of the CPU quota. Inside a container /sys/fs/cgroup is the container's
# own cgroup (its cgroup namespace), so the quota read there is the container's.
CGROUP_ROOT = Path("/sys/fs/cgroup")
# cgroup v2: one file, "<quota> <period>" in microseconds, or "max <period>" for no quota.
CGROUP_V2_CPU_MAX = "cpu.max"
CGROUP_V2_NO_QUOTA = "max"
# cgroup v1: the cpu controller is mounted as cpu/ (often a link to cpu,cpuacct/); its
# quota file holds -1 for no quota.
CGROUP_V1_CPU_FOLDERS = ("cpu", "cpu,cpuacct")
CGROUP_V1_QUOTA = "cpu.cfs_quota_us"
CGROUP_V1_PERIOD = "cpu.cfs_period_us"
CGROUP_V1_NO_QUOTA = -1
WHOLE_NUMBER = re.compile(r"-?[0-9]+")

# Where the thread count of a v2 process came from (the column thread_source).
SOURCE_SETTING = THREADS_VARIABLE  # a number in HMREC_V2_THREADS
SOURCE_CGROUP_V2 = "cgroup v2 cpu.max"
SOURCE_CGROUP_V1 = "cgroup v1 cpu.cfs_quota_us"
SOURCE_AFFINITY = "affinity mask"
# The text of the column cpu_quota when the container has no quota.
NO_QUOTA = "none"

RUNTIME_COLUMNS: tuple[str, ...] = (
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
# The device fields (v2-s1-m2), recorded by the v2 records next to RUNTIME_COLUMNS.
DEVICE_COLUMNS: tuple[str, ...] = (
    "device",
    "accelerator",
    "accelerator_count",
    "torch_build",
    "cuda_version",
)


@dataclass(frozen=True)
class Accelerator:
    """The accelerator a machine type of a v2 job carries (v2-s1-m2).

    Attributes:
        type: Vertex AI's name, e.g. "NVIDIA_TESLA_T4".
        count: How many per machine.
        memory_gb: Memory of one accelerator in GB (Google's number).
    """

    type: str
    count: int
    memory_gb: float


@dataclass(frozen=True)
class MachineType:
    """One machine type of configs/v2/runtime.yaml.

    Attributes:
        name: E.g. "c4-highcpu-16".
        vcpus: vCPUs of the machine type (Google's number).
        memory_gb: Memory of the machine type in GB (1 GB = 1024**3 bytes).
        memory_limit_gb: The memory line of one process of a v2 job on it.
        max_parallel_jobs: How many v2 jobs of this machine type may run at once
            (the region's quota; infra/operate.sh v2-submit checks it).
        accelerator: Its accelerator, or None for a CPU machine type.
    """

    name: str
    vcpus: int
    memory_gb: float
    memory_limit_gb: float
    max_parallel_jobs: int
    accelerator: Accelerator | None


@dataclass(frozen=True)
class TorchBuild:
    """The torch build of a process, read from the package's files (no import).

    Attributes:
        version: The installed version, e.g. "2.15.0+cpu" or "2.15.0+cu132", or
            "not installed".
        cuda: The CUDA version of the build, e.g. "13.2"; None for a CPU build.
    """

    version: str
    cuda: str | None


@dataclass(frozen=True)
class V2RuntimeConfig:
    """configs/v2/runtime.yaml.

    Attributes:
        machine_types: Name -> machine type.
        state_folders: The folders of the v2 bucket a v2 state root may lie in.
        max_relative_difference: The threshold of the sanity check against the
            stage-1 record (docs/v1/mlops.md §8.3).
    """

    machine_types: Mapping[str, MachineType]
    state_folders: tuple[str, ...]
    max_relative_difference: float


@dataclass(frozen=True)
class CpuQuota:
    """The CPU quota of the container this process runs in.

    Attributes:
        cpus: The quota in CPUs: quota / period, e.g. 13.0 for "1300000 100000".
            It need not be whole (`docker run --cpus 1.5` gives 1.5).
        source: The file it was read from: SOURCE_CGROUP_V2 or SOURCE_CGROUP_V1.
    """

    cpus: float
    source: str


@dataclass(frozen=True)
class ProcessResources:
    """The CPUs and the memory THIS process sees.

    Attributes:
        logical_cpus: CPUs of the machine (os.cpu_count).
        usable_cpus: CPUs this process may run on: its affinity mask on Linux,
            all CPUs on macOS (which has no affinity mask).
        cpu_quota: The CPU quota of its container; None without a quota (the
            laptop, or a container started without one).
        memory_total_gb: Physical memory of the machine as the kernel reports it.
    """

    logical_cpus: int
    usable_cpus: int
    cpu_quota: CpuQuota | None
    memory_total_gb: float


@dataclass(frozen=True)
class ThreadCount:
    """The thread count of a v2 process and where it came from.

    Attributes:
        count: The thread count every library gets.
        source: SOURCE_SETTING (a number in HMREC_V2_THREADS), SOURCE_CGROUP_V2
            or SOURCE_CGROUP_V1 (the floor of the container's quota), or
            SOURCE_AFFINITY (the CPUs the process may run on).
    """

    count: int
    source: str


@dataclass(frozen=True)
class V2Runtime:
    """What a v2 process runs on, and the settings it runs with.

    Attributes:
        machine_type: The machine type of the job (from the environment).
        machine_vcpus: Its vCPUs according to configs/v2/runtime.yaml.
        machine_memory_gb: Its memory according to configs/v2/runtime.yaml.
        logical_cpus: CPUs the process sees.
        usable_cpus: CPUs the process may run on.
        cpu_quota: The CPU quota of its container in CPUs, None without one.
        memory_total_gb: Memory the process sees.
        thread_setting: HMREC_V2_THREADS as given: a number or "all".
        num_threads: The thread count every library gets.
        thread_source: Where num_threads came from (ThreadCount.source).
        memory_limit_gb: The memory line of one process.
        image_digest: The registry digest of the image.
        device: "cpu" or "cuda" (HMREC_V2_DEVICE; "cpu" when absent).
        accelerator: The accelerator type of the machine type, or "none".
        accelerator_count: How many accelerators it carries (0 without one).
        torch_build: The torch build of the process (TorchBuild.version).
        cuda_version: The CUDA version of that build, or "none".
    """

    machine_type: str
    machine_vcpus: int
    machine_memory_gb: float
    logical_cpus: int
    usable_cpus: int
    cpu_quota: float | None
    memory_total_gb: float
    thread_setting: str
    num_threads: int
    thread_source: str
    memory_limit_gb: float
    image_digest: str
    device: str = CPU_DEVICE
    accelerator: str = NO_ACCELERATOR
    accelerator_count: int = 0
    torch_build: str = NOT_INSTALLED
    cuda_version: str = NO_CUDA

    def columns(self) -> dict[str, str]:
        """The fields as text, in the order of RUNTIME_COLUMNS (for records and tables).

        A container without a CPU quota has cpu_quota "none".
        """
        columns = {name: str(getattr(self, name)) for name in RUNTIME_COLUMNS}
        if self.cpu_quota is None:
            columns["cpu_quota"] = NO_QUOTA
        return columns

    def device_columns(self) -> dict[str, str]:
        """The device fields as text, in the order of DEVICE_COLUMNS (v2-s1-m2)."""
        return {name: str(getattr(self, name)) for name in DEVICE_COLUMNS}


# ---------------------------------------------------------------- the config file


def parse_machine_type(name: str, raw: Mapping[str, Any]) -> MachineType:
    """One entry of machine_types.

    Raises:
        ValueError: If a key is missing or unknown, a value is not positive, or
            the memory line is not below the machine's memory.
    """
    where = f"v2 runtime.machine_types.{name}"
    # "accelerator" is the one key a machine type may leave out (a CPU machine type).
    keys = {"vcpus", "memory_gb", "memory_limit_gb", "max_parallel_jobs"}
    accelerator = None
    if "accelerator" in raw:
        keys.add("accelerator")
        accelerator = parse_accelerator(
            get_mapping(raw, "accelerator", where), f"{where}.accelerator"
        )
    check_keys(raw, keys, where)
    machine = MachineType(
        name=name,
        vcpus=get_int(raw, "vcpus", where),
        memory_gb=get_float(raw, "memory_gb", where),
        memory_limit_gb=get_float(raw, "memory_limit_gb", where),
        max_parallel_jobs=get_int(raw, "max_parallel_jobs", where),
        accelerator=accelerator,
    )
    require_positive(machine.vcpus, f"{where}.vcpus")
    require_positive(machine.max_parallel_jobs, f"{where}.max_parallel_jobs")
    require_positive(machine.memory_limit_gb, f"{where}.memory_limit_gb")
    if machine.memory_limit_gb >= machine.memory_gb:
        raise ValueError(
            f"{where}: memory_limit_gb {machine.memory_limit_gb} must be below the machine's "
            f"memory_gb {machine.memory_gb}"
        )
    return machine


def parse_accelerator(raw: Mapping[str, Any], where: str) -> Accelerator:
    """The accelerator of a machine type (type, count, memory_gb).

    Raises:
        ValueError: If a key is missing or unknown, or a number is not positive.
    """
    check_keys(raw, {"type", "count", "memory_gb"}, where)
    accelerator = Accelerator(
        type=str(raw["type"]),
        count=get_int(raw, "count", where),
        memory_gb=get_float(raw, "memory_gb", where),
    )
    if not accelerator.type:
        raise ValueError(f"{where}.type: give Vertex AI's name, e.g. NVIDIA_TESLA_T4")
    require_positive(accelerator.count, f"{where}.count")
    require_positive(accelerator.memory_gb, f"{where}.memory_gb")
    return accelerator


def parse_v2_runtime_config(raw: Mapping[str, Any]) -> V2RuntimeConfig:
    """Build a V2RuntimeConfig from the parsed YAML.

    Raises:
        ValueError: If a key is missing or unknown, or a value is malformed.
    """
    check_keys(raw, {"machine_types", "state_folders", "sanity_check"}, "v2 runtime")
    raw_machines = get_mapping(raw, "machine_types", "v2 runtime")
    if not raw_machines:
        raise ValueError("v2 runtime.machine_types: at least one machine type is needed")
    machines = {
        str(name): parse_machine_type(str(name), get_mapping(raw_machines, name, "machine_types"))
        for name in raw_machines
    }
    folders = get_str_list(raw, "state_folders", "v2 runtime")
    if not folders or any("/" in folder for folder in folders):
        raise ValueError(f"v2 runtime.state_folders: plain folder names, got {folders!r}")
    sanity = get_mapping(raw, "sanity_check", "v2 runtime")
    check_keys(sanity, {"max_relative_difference"}, "v2 runtime.sanity_check")
    threshold = get_float(sanity, "max_relative_difference", "v2 runtime.sanity_check")
    require_positive(threshold, "v2 runtime.sanity_check.max_relative_difference")
    return V2RuntimeConfig(
        machine_types=machines, state_folders=folders, max_relative_difference=threshold
    )


def load_v2_runtime_config(path: Path = DEFAULT_CONFIG_FILE) -> V2RuntimeConfig:
    """Read configs/v2/runtime.yaml."""
    return parse_v2_runtime_config(load_yaml(path))


# ---------------------------------------------------------------- reading the process


def parse_cgroup_v2_cpu_max(text: str) -> float | None:
    """The CPU quota in a cgroup v2 `cpu.max` file, in CPUs; None for no quota.

    "1300000 100000" -> 13.0 (1.3 s of CPU time per 0.1 s period); "max 100000" -> None.

    Raises:
        ValueError: If the text is not "<quota> <period>" with positive whole numbers.
    """
    fields = text.split()
    if len(fields) != 2 or not fields[1].isdigit():
        raise ValueError(f"{CGROUP_V2_CPU_MAX} must hold '<quota> <period>', got {text!r}")
    quota, period = fields
    if quota == CGROUP_V2_NO_QUOTA:
        return None
    if not quota.isdigit() or int(quota) == 0 or int(period) == 0:
        raise ValueError(f"{CGROUP_V2_CPU_MAX} must hold positive whole numbers, got {text!r}")
    return int(quota) / int(period)


def parse_cgroup_v1_cpu_quota(quota_text: str, period_text: str) -> float | None:
    """The CPU quota in the cgroup v1 files, in CPUs; None for no quota (a quota of -1).

    cpu.cfs_quota_us "1300000" and cpu.cfs_period_us "100000" -> 13.0.

    Raises:
        ValueError: If a file holds no whole number, or the quota or the period
            is zero or below (other than the -1 of no quota).
    """
    quota_value = quota_text.strip()
    period_value = period_text.strip()
    if WHOLE_NUMBER.fullmatch(quota_value) is None or WHOLE_NUMBER.fullmatch(period_value) is None:
        raise ValueError(
            f"{CGROUP_V1_QUOTA} and {CGROUP_V1_PERIOD} must hold whole numbers, "
            f"got {quota_text!r} and {period_text!r}"
        )
    quota = int(quota_value)
    period = int(period_value)
    if quota == CGROUP_V1_NO_QUOTA:
        return None
    if quota <= 0 or period <= 0:
        raise ValueError(
            f"{CGROUP_V1_QUOTA} {quota} and {CGROUP_V1_PERIOD} {period} must be positive "
            f"(or the quota {CGROUP_V1_NO_QUOTA} for no quota)"
        )
    return quota / period


def read_cpu_quota(cgroup_root: Path = CGROUP_ROOT) -> CpuQuota | None:
    """The CPU quota of the container this process runs in, or None.

    cgroup v2 first: if `cpu.max` exists, it decides (a quota, or "max" for none).
    Only where it does not exist are the cgroup v1 files read, in cpu/ and then
    cpu,cpuacct/. On macOS none of the files exists, so the answer is None.

    Args:
        cgroup_root: Where the cgroup files are mounted (/sys/fs/cgroup; tests
            give a folder of their own).

    Raises:
        ValueError: If a file exists but is malformed (see the two parsers).
    """
    cpu_max = cgroup_root / CGROUP_V2_CPU_MAX
    if cpu_max.is_file():
        cpus = parse_cgroup_v2_cpu_max(cpu_max.read_text())
        return None if cpus is None else CpuQuota(cpus, SOURCE_CGROUP_V2)
    for folder in CGROUP_V1_CPU_FOLDERS:
        quota_file = cgroup_root / folder / CGROUP_V1_QUOTA
        period_file = cgroup_root / folder / CGROUP_V1_PERIOD
        if quota_file.is_file() and period_file.is_file():
            cpus = parse_cgroup_v1_cpu_quota(quota_file.read_text(), period_file.read_text())
            return None if cpus is None else CpuQuota(cpus, SOURCE_CGROUP_V1)
    return None


def read_process_resources() -> ProcessResources:
    """The CPUs and the memory of THIS process (no file of the project is read)."""
    logical_cpus = os.cpu_count() or 0
    usable_cpus = logical_cpus
    # A literal, not LINUX: the type checker knows os.sched_getaffinity only on Linux.
    if sys.platform == "linux":
        # The affinity mask: the CPUs the scheduler may run this process on.
        usable_cpus = len(os.sched_getaffinity(0))
    memory_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return ProcessResources(
        logical_cpus=logical_cpus,
        usable_cpus=usable_cpus,
        cpu_quota=read_cpu_quota(),
        memory_total_gb=memory_bytes / BYTES_PER_GB,
    )


def default_thread_count(resources: ProcessResources) -> ThreadCount:
    """The thread count of the setting "all": the CPUs the container may use.

    The floor of the container's CPU quota (docs/decisions.md, 2026-12-02): a
    quota of 13.5 CPUs gives 13 threads, so that no more threads run than whole
    CPUs of time. Without a quota: the CPUs in the affinity mask. A quota above
    the affinity mask cannot be used (the process runs on no more CPUs than the
    mask holds), so the count is then the mask's, and the source says so.

    Raises:
        ValueError: If the quota is below one CPU (no thread count fits it; give
            the job a number instead).
    """
    quota = resources.cpu_quota
    if quota is None:
        return ThreadCount(resources.usable_cpus, SOURCE_AFFINITY)
    quota_threads = math.floor(quota.cpus)
    if quota_threads < 1:
        raise ValueError(
            f"the container's CPU quota is {quota.cpus:g} CPUs ({quota.source}), below one "
            f"CPU: set {THREADS_VARIABLE} to a number"
        )
    if quota_threads > resources.usable_cpus:
        return ThreadCount(resources.usable_cpus, SOURCE_AFFINITY)
    return ThreadCount(quota_threads, quota.source)


def resolve_thread_setting(setting: str, resources: ProcessResources) -> ThreadCount:
    """The thread count a setting gives on a process with `resources`.

    Args:
        setting: "all", or a positive whole number such as "16".
        resources: The CPUs the process sees.

    Returns:
        default_thread_count for "all"; the number otherwise, from SOURCE_SETTING.
        A number may be above the container's quota (16 threads on a quota of 13
        ran in v2-s1-m0): it overrides the default.

    Raises:
        ValueError: If the setting is neither, or asks for more threads than
            the process may run on (most likely a mistake in the job's settings).
    """
    if setting == ALL_CPUS:
        return default_thread_count(resources)
    if not setting.isdigit() or int(setting) <= 0:
        raise ValueError(
            f"{THREADS_VARIABLE} must be a positive number or {ALL_CPUS!r}, got {setting!r}"
        )
    threads = int(setting)
    if threads > resources.usable_cpus:
        raise ValueError(
            f"{THREADS_VARIABLE}={threads} asks for more threads than the "
            f"{resources.usable_cpus} CPUs this process may use"
        )
    return ThreadCount(threads, SOURCE_SETTING)


def torch_cuda_version(version_file_text: str) -> str | None:
    """The CUDA version a torch build was made with, from the text of torch/version.py.

    Returns:
        E.g. "13.2"; None for a CPU build (the file says `cuda = None`).

    Raises:
        ValueError: If the file names no CUDA version at all.
    """
    match = TORCH_CUDA_LINE.search(version_file_text)
    if match is None:
        raise ValueError("torch/version.py has no line `cuda = ...`")
    value = match.group(1) or match.group(2)
    return value or None


def read_torch_build() -> TorchBuild:
    """The torch build installed in this environment, read from its files (no import).

    torch is not imported: this is also read by LightGBM processes, and torch and
    LightGBM never share a process (AGENTS.md §5).
    """
    try:
        distribution = importlib.metadata.distribution("torch")
    except importlib.metadata.PackageNotFoundError:
        return TorchBuild(version=NOT_INSTALLED, cuda=None)
    version_file = Path(str(distribution.locate_file("torch/version.py")))
    return TorchBuild(
        version=distribution.version,
        cuda=torch_cuda_version(version_file.read_text(encoding="utf-8")),
    )


def resolve_device(environment: Mapping[str, str], machine: MachineType, build: TorchBuild) -> str:
    """The device of a v2 process: "cpu" unless HMREC_V2_DEVICE says "cuda".

    Raises:
        ValueError: If the value is not a device; if "cuda" is asked for on a
            machine type without an accelerator, or a machine type with one is
            used without "cuda" (a GPU job runs on its GPU); if "cuda" meets a
            torch build without CUDA (a GPU job runs the GPU image).
    """
    device = environment.get(DEVICE_VARIABLE, "") or CPU_DEVICE
    if device not in DEVICES:
        raise ValueError(f"{DEVICE_VARIABLE} must be one of {list(DEVICES)}, got {device!r}")
    if device == CUDA_DEVICE and machine.accelerator is None:
        raise ValueError(f"{DEVICE_VARIABLE}=cuda on {machine.name}, which has no accelerator")
    if device != CUDA_DEVICE and machine.accelerator is not None:
        raise ValueError(
            f"{machine.name} carries {machine.accelerator.type}: a job on it sets "
            f"{DEVICE_VARIABLE}=cuda (infra/operate.sh v2-submit does)"
        )
    if device == CUDA_DEVICE and build.cuda is None:
        raise ValueError(
            f"{DEVICE_VARIABLE}=cuda needs a CUDA build of torch, got {build.version!r}: "
            "a GPU job runs the GPU image"
        )
    return device


def runtime_from(
    environment: Mapping[str, str],
    config: V2RuntimeConfig,
    resources: ProcessResources,
    build: TorchBuild | None = None,
) -> V2Runtime | None:
    """The v2 runtime the environment describes (no IO).

    Args:
        environment: The environment of the process.
        config: configs/v2/runtime.yaml.
        resources: The CPUs and memory the process sees.
        build: The torch build of the process (read_torch_build); None records
            "not installed".

    Returns:
        None if HMREC_V2_THREADS is absent (not a v2 process); the runtime otherwise.

    Raises:
        ValueError: If only some of the variables are set; if the machine type
            is not in the config; if the thread setting or the image digest is
            malformed; if "all" meets a CPU quota below one CPU; see also
            resolve_device.
    """
    setting = environment.get(THREADS_VARIABLE, "")
    machine_name = environment.get(MACHINE_TYPE_VARIABLE, "")
    if setting == "":
        if machine_name != "":
            raise ValueError(f"{MACHINE_TYPE_VARIABLE} is set but {THREADS_VARIABLE} is not")
        return None
    if machine_name not in config.machine_types:
        raise ValueError(
            f"{MACHINE_TYPE_VARIABLE} is {machine_name!r}; a v2 process needs one of "
            f"{sorted(config.machine_types)} (configs/v2/runtime.yaml)"
        )
    digest = environment.get(IMAGE_DIGEST_VARIABLE, "")
    if IMAGE_DIGEST.fullmatch(digest) is None:
        raise ValueError(
            f"a v2 process records its image: {IMAGE_DIGEST_VARIABLE} must be "
            f"sha256:<64 hex characters>, got {digest!r}"
        )
    machine = config.machine_types[machine_name]
    threads = resolve_thread_setting(setting, resources)
    build = TorchBuild(version=NOT_INSTALLED, cuda=None) if build is None else build
    device = resolve_device(environment, machine, build)
    accelerator = machine.accelerator
    return V2Runtime(
        machine_type=machine.name,
        machine_vcpus=machine.vcpus,
        machine_memory_gb=machine.memory_gb,
        logical_cpus=resources.logical_cpus,
        usable_cpus=resources.usable_cpus,
        cpu_quota=None if resources.cpu_quota is None else resources.cpu_quota.cpus,
        memory_total_gb=resources.memory_total_gb,
        thread_setting=setting,
        num_threads=threads.count,
        thread_source=threads.source,
        memory_limit_gb=machine.memory_limit_gb,
        image_digest=digest,
        device=device,
        accelerator=NO_ACCELERATOR if accelerator is None else accelerator.type,
        accelerator_count=0 if accelerator is None else accelerator.count,
        torch_build=build.version,
        cuda_version=NO_CUDA if build.cuda is None else build.cuda,
    )


def read_v2_runtime(
    environment: Mapping[str, str] | None = None, config_file: Path = DEFAULT_CONFIG_FILE
) -> V2Runtime | None:
    """The v2 runtime of THIS process, or None (the one place that reads the setting).

    Args:
        environment: The environment; None means os.environ.
        config_file: configs/v2/runtime.yaml (read only for a v2 process).

    Raises:
        ValueError: See runtime_from.
    """
    environment = os.environ if environment is None else environment
    if (
        environment.get(THREADS_VARIABLE, "") == ""
        and environment.get(MACHINE_TYPE_VARIABLE, "") == ""
    ):
        return None
    return runtime_from(
        environment,
        load_v2_runtime_config(config_file),
        read_process_resources(),
        read_torch_build(),
    )


def read_v2_milestone(environment: Mapping[str, str] | None = None) -> str:
    """The milestone of THIS job (HMREC_V2_MILESTONE), or "" outside a v2 job.

    infra/operate.sh v2-submit sets it in every v2 job from --milestone. A process started
    another way (the laptop, a test) has none.

    Args:
        environment: The environment; None means os.environ.
    """
    environment = os.environ if environment is None else environment
    return environment.get(MILESTONE_VARIABLE, "")


# ---------------------------------------------------------------- applying it


def with_v2_runtime(base: BaseConfig, runtime: V2Runtime) -> BaseConfig:
    """configs/base.yaml with the thread count and the memory line of the v2 runtime.

    Every other value (seed, chunk sizes, roots, the sampling interval of the
    memory tracker) stays as configs/base.yaml has it: chunk sizes change memory
    and speed, never a result, and they are not changed with the thread count.
    """
    memory = replace(base.memory, limit_gb=runtime.memory_limit_gb)
    return replace(base, num_threads=runtime.num_threads, memory=memory)


def require_v2_state_root(
    state_root: Path, project_root: Path, calibration: bool, state_folders: tuple[str, ...]
) -> None:
    """Fail unless a v2 process keeps its state in a v2 state root.

    A v2 state root is a folder directly inside one of the state folders of
    configs/v2/runtime.yaml, outside the repository, e.g.
    /gcs/<v2 bucket>/states/<name>. So a v2 run never writes into the state of
    stage 3 (artifacts/pipeline/, the mounted prefix of the stage-3 bucket) or
    into a result table of the repository.

    Args:
        state_root: The state folder of the tick (hmrec.paths: pipeline_state_dir).
        project_root: The repository root.
        calibration: True for a calibration tick of stage 3.
        state_folders: The allowed folders (configs/v2/runtime.yaml).

    Raises:
        ValueError: With what is wrong.
    """
    if calibration:
        raise ValueError(
            "a calibration tick measures a platform for stage 3; a v2 process does not run one"
        )
    if not state_root.is_absolute():
        raise ValueError(f"a v2 state root is an absolute path, got {state_root}")
    if state_root == project_root or project_root in state_root.parents:
        raise ValueError(
            f"a v2 state root lies outside the repository, got {state_root}; set "
            "HMREC_PIPELINE_STATE_ROOT to a folder of the v2 bucket"
        )
    if state_root.parent.name not in state_folders:
        raise ValueError(
            f"a v2 state root lies directly inside one of {list(state_folders)} of the v2 "
            f"bucket, got {state_root}"
        )
