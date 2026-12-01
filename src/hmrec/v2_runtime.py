"""The runtime of v2: thread count, memory line and runtime record of a v2 job.

Why it exists (docs/proposal.md §7; docs/decisions.md, 2026-12-01): v2 jobs run on
cloud machines with more CPUs than the laptop. The 6 threads of configs/base.yaml
were a limit of the laptop, not a rule of v2, so a v2 job uses the CPUs of its
machine. Results differ slightly with the thread count, so every v2 run records
its machine type, its logical CPUs, its thread count and its image digest, and
v2 compares only runs of the same machine type and thread count.

Where the setting lives. The ENVIRONMENT of the process says that it is a v2
process and what it runs on; this module is the one place that reads it:

    HMREC_V2_THREADS        a positive number, or "all": the logical CPUs this
                            process may use (its affinity mask on Linux). Its
                            presence makes the process a v2 process.
    HMREC_V2_MACHINE_TYPE   the machine type the job was submitted on, e.g.
                            "c4-highcpu-16" (the process cannot ask for it).
    HMREC_IMAGE_DIGEST      the registry digest of the image (as in stage 3).

The numbers belong to configs/v2/runtime.yaml: the machine types, the memory
line of each, and the folders a v2 state root may lie in. infra/operate.sh sets
the three variables when it submits a v2 job.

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
BYTES_PER_GB = 1024**3

# src/hmrec/v2_runtime.py -> parents[2] = repository root. Built by hand, like
# hmrec.threads.DEFAULT_BASE_CONFIG_FILE, because hmrec.threads uses it before polars is
# imported. Everything else takes the file from hmrec.paths (v2_runtime_config_file).
DEFAULT_CONFIG_FILE = Path(__file__).resolve().parents[2] / "configs" / "v2" / "runtime.yaml"

RUNTIME_COLUMNS: tuple[str, ...] = (
    "machine_type",
    "machine_vcpus",
    "machine_memory_gb",
    "logical_cpus",
    "usable_cpus",
    "memory_total_gb",
    "thread_setting",
    "num_threads",
    "memory_limit_gb",
    "image_digest",
)


@dataclass(frozen=True)
class MachineType:
    """One machine type of configs/v2/runtime.yaml.

    Attributes:
        name: E.g. "c4-highcpu-16".
        vcpus: vCPUs of the machine type (Google's number).
        memory_gb: Memory of the machine type in GB (1 GB = 1024**3 bytes).
        memory_limit_gb: The memory line of one process of a v2 job on it.
    """

    name: str
    vcpus: int
    memory_gb: float
    memory_limit_gb: float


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
class ProcessResources:
    """The CPUs and the memory THIS process sees.

    Attributes:
        logical_cpus: CPUs of the machine (os.cpu_count).
        usable_cpus: CPUs this process may run on: its affinity mask on Linux,
            all CPUs on macOS (which has no affinity mask).
        memory_total_gb: Physical memory of the machine as the kernel reports it.
    """

    logical_cpus: int
    usable_cpus: int
    memory_total_gb: float


@dataclass(frozen=True)
class V2Runtime:
    """What a v2 process runs on, and the settings it runs with.

    Attributes:
        machine_type: The machine type of the job (from the environment).
        machine_vcpus: Its vCPUs according to configs/v2/runtime.yaml.
        machine_memory_gb: Its memory according to configs/v2/runtime.yaml.
        logical_cpus: CPUs the process sees.
        usable_cpus: CPUs the process may run on.
        memory_total_gb: Memory the process sees.
        thread_setting: HMREC_V2_THREADS as given: a number or "all".
        num_threads: The thread count every library gets.
        memory_limit_gb: The memory line of one process.
        image_digest: The registry digest of the image.
    """

    machine_type: str
    machine_vcpus: int
    machine_memory_gb: float
    logical_cpus: int
    usable_cpus: int
    memory_total_gb: float
    thread_setting: str
    num_threads: int
    memory_limit_gb: float
    image_digest: str

    def columns(self) -> dict[str, str]:
        """The fields as text, in the order of RUNTIME_COLUMNS (for records and tables)."""
        return {name: str(getattr(self, name)) for name in RUNTIME_COLUMNS}


# ---------------------------------------------------------------- the config file


def parse_machine_type(name: str, raw: Mapping[str, Any]) -> MachineType:
    """One entry of machine_types.

    Raises:
        ValueError: If a key is missing or unknown, a value is not positive, or
            the memory line is not below the machine's memory.
    """
    where = f"v2 runtime.machine_types.{name}"
    check_keys(raw, {"vcpus", "memory_gb", "memory_limit_gb"}, where)
    machine = MachineType(
        name=name,
        vcpus=get_int(raw, "vcpus", where),
        memory_gb=get_float(raw, "memory_gb", where),
        memory_limit_gb=get_float(raw, "memory_limit_gb", where),
    )
    require_positive(machine.vcpus, f"{where}.vcpus")
    require_positive(machine.memory_limit_gb, f"{where}.memory_limit_gb")
    if machine.memory_limit_gb >= machine.memory_gb:
        raise ValueError(
            f"{where}: memory_limit_gb {machine.memory_limit_gb} must be below the machine's "
            f"memory_gb {machine.memory_gb}"
        )
    return machine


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


def read_process_resources() -> ProcessResources:
    """The CPUs and the memory of THIS process (no file of the project is read)."""
    logical_cpus = os.cpu_count() or 0
    usable_cpus = logical_cpus
    # A literal, not LINUX: the type checker knows os.sched_getaffinity only on Linux.
    if sys.platform == "linux":
        # The affinity mask: the CPUs the scheduler may run this process on.
        usable_cpus = len(os.sched_getaffinity(0))
    memory_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return ProcessResources(logical_cpus, usable_cpus, memory_bytes / BYTES_PER_GB)


def resolve_thread_setting(setting: str, usable_cpus: int) -> int:
    """The thread count a setting gives on a process with `usable_cpus` CPUs.

    Args:
        setting: "all", or a positive whole number such as "16".
        usable_cpus: CPUs the process may run on.

    Returns:
        `usable_cpus` for "all"; the number otherwise.

    Raises:
        ValueError: If the setting is neither, or asks for more threads than
            the process has CPUs (most likely a mistake in the job's settings).
    """
    if setting == ALL_CPUS:
        return usable_cpus
    if not setting.isdigit() or int(setting) <= 0:
        raise ValueError(
            f"{THREADS_VARIABLE} must be a positive number or {ALL_CPUS!r}, got {setting!r}"
        )
    threads = int(setting)
    if threads > usable_cpus:
        raise ValueError(
            f"{THREADS_VARIABLE}={threads} asks for more threads than the {usable_cpus} CPUs "
            "this process may use"
        )
    return threads


def runtime_from(
    environment: Mapping[str, str], config: V2RuntimeConfig, resources: ProcessResources
) -> V2Runtime | None:
    """The v2 runtime the environment describes (no IO).

    Args:
        environment: The environment of the process.
        config: configs/v2/runtime.yaml.
        resources: The CPUs and memory the process sees.

    Returns:
        None if HMREC_V2_THREADS is absent (not a v2 process); the runtime otherwise.

    Raises:
        ValueError: If only some of the variables are set; if the machine type
            is not in the config; if the thread setting or the image digest is
            malformed.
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
    return V2Runtime(
        machine_type=machine.name,
        machine_vcpus=machine.vcpus,
        machine_memory_gb=machine.memory_gb,
        logical_cpus=resources.logical_cpus,
        usable_cpus=resources.usable_cpus,
        memory_total_gb=resources.memory_total_gb,
        thread_setting=setting,
        num_threads=resolve_thread_setting(setting, resources.usable_cpus),
        memory_limit_gb=machine.memory_limit_gb,
        image_digest=digest,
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
    return runtime_from(environment, load_v2_runtime_config(config_file), read_process_resources())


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
