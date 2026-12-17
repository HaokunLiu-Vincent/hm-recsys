"""What a cloud run cost, from its run time: a Cloud Run execution (M13) or a v2 job.

A Cloud Run job is billed for the time its instance runs: the vCPUs and the
memory of the job's shape, each per second. This module turns the start and end
of an execution into billed vCPU-seconds, GiB-seconds and a cost, and keeps one
row per execution in results/m13_cloud/executions.csv.

It is an ESTIMATE from run times and list prices (configs/m13_cloud.yaml): the
bill itself is not read, the monthly free tier is not subtracted, and storage and
network are not included. The run time is the time from the start of the
execution to its completion as Cloud Run reports them.

v2 (docs/proposal.md §7): a v2 job is a Vertex AI custom training job, billed for
the time its machine runs, at a price per hour of its machine type
(configs/v2/cloud.yaml). One row per job goes to results/v2_s<n>_m<n>/jobs.csv,
built from the job's own description (`bash infra/operate.sh v2-describe <job>
json`). The row holds no project, bucket or project number: the job by its id,
the state root by its key below the bucket. The M13 functions above are unchanged.

Bottom layer: this module imports only the standard library and hmrec.config. It
names no project, bucket or account.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from hmrec.config import (
    check_keys,
    get_float,
    get_int,
    get_mapping,
    get_str,
    load_yaml,
    require_positive,
)

EXECUTION_COLUMNS: tuple[str, ...] = (
    "label",
    "kind",
    "execution",
    "started_by",
    "image_commit",
    "started_at_utc",
    "finished_at_utc",
    "wall_seconds",
    "cpu",
    "memory_gib",
    "vcpu_seconds",
    "gib_seconds",
    "cost_usd",
    "max_memory_fraction",
    "max_memory_gib",
    "state_bytes",
    "outcome",
)


@dataclass(frozen=True)
class CloudConfig:
    """configs/m13_cloud.yaml.

    Attributes:
        cpu: vCPUs of the job.
        memory_gib: Memory of the job in GiB.
        usd_per_vcpu_second: List price of one vCPU for one second.
        usd_per_gib_second: List price of one GiB of memory for one second.
    """

    cpu: int
    memory_gib: int
    usd_per_vcpu_second: float
    usd_per_gib_second: float


def parse_cloud_config(raw: Mapping[str, object]) -> CloudConfig:
    """Build a CloudConfig from the parsed YAML.

    Raises:
        ValueError: If a key is missing or unknown, or a value is not positive.
    """
    check_keys(raw, {"job", "prices"}, "m13_cloud.yaml")
    job = get_mapping(raw, "job", "m13_cloud.yaml")
    prices = get_mapping(raw, "prices", "m13_cloud.yaml")
    check_keys(job, {"cpu", "memory_gib"}, "m13_cloud.yaml: job")
    check_keys(prices, {"usd_per_vcpu_second", "usd_per_gib_second"}, "m13_cloud.yaml: prices")
    config = CloudConfig(
        cpu=get_int(job, "cpu", "job"),
        memory_gib=get_int(job, "memory_gib", "job"),
        usd_per_vcpu_second=get_float(prices, "usd_per_vcpu_second", "prices"),
        usd_per_gib_second=get_float(prices, "usd_per_gib_second", "prices"),
    )
    values = (config.cpu, config.memory_gib, config.usd_per_vcpu_second, config.usd_per_gib_second)
    if min(values) <= 0:
        raise ValueError(f"m13_cloud.yaml: every value must be > 0, got {config}")
    return config


def load_cloud_config(path: Path) -> CloudConfig:
    """Read configs/m13_cloud.yaml."""
    return parse_cloud_config(load_yaml(path))


@dataclass(frozen=True)
class ExecutionCost:
    """The billed quantities of one execution.

    Attributes:
        wall_seconds: Seconds from the start of the execution to its completion.
        vcpu_seconds: wall_seconds x vCPUs.
        gib_seconds: wall_seconds x GiB.
        cost_usd: vcpu_seconds x price + gib_seconds x price.
    """

    wall_seconds: float
    vcpu_seconds: float
    gib_seconds: float
    cost_usd: float


def execution_cost(started: datetime, finished: datetime, config: CloudConfig) -> ExecutionCost:
    """The cost of an execution that ran from `started` to `finished`.

    Example: 900 s at 6 vCPU and 24 GiB = 5,400 vCPU-s and 21,600 GiB-s
    = 5,400 x 0.000018 + 21,600 x 0.000002 = 0.0972 + 0.0432 = 0.1404 USD.

    Args:
        started: Start of the execution (timezone-aware).
        finished: Completion of the execution (timezone-aware).
        config: The job's shape and the prices.

    Raises:
        ValueError: If a time has no timezone or the end is before the start.
    """
    if started.tzinfo is None or finished.tzinfo is None:
        raise ValueError("the start and the end of an execution need a timezone")
    seconds = (finished - started).total_seconds()
    if seconds < 0:
        raise ValueError(f"the execution ended ({finished}) before it started ({started})")
    vcpu_seconds = seconds * config.cpu
    gib_seconds = seconds * config.memory_gib
    cost = vcpu_seconds * config.usd_per_vcpu_second + gib_seconds * config.usd_per_gib_second
    return ExecutionCost(seconds, vcpu_seconds, gib_seconds, cost)


def execution_row(
    label: str,
    kind: str,
    execution: str,
    started_by: str,
    image_commit: str,
    started: datetime,
    finished: datetime,
    max_memory_fraction: float | None,
    state_bytes: int | None,
    outcome: str,
    config: CloudConfig,
) -> dict[str, str]:
    """One row of results/m13_cloud/executions.csv.

    Args:
        label: What ran, e.g. "V1" or "smoke test".
        kind: "smoke", "calibration", "eval" or "serve".
        execution: The name Cloud Run gave the execution.
        started_by: "operator" or "scheduler".
        image_commit: The commit the job's image was built from.
        started: Start of the execution.
        finished: Completion of the execution.
        max_memory_fraction: The highest memory use of the instance as a share
            of its limit (Cloud Monitoring), or None if it was not read.
        state_bytes: Bytes under the state prefix after the execution, or None.
        outcome: "succeeded" or "failed".
        config: The job's shape and the prices.
    """
    cost = execution_cost(started, finished, config)
    fraction = "" if max_memory_fraction is None else repr(max_memory_fraction)
    memory = "" if max_memory_fraction is None else repr(max_memory_fraction * config.memory_gib)
    return {
        "label": label,
        "kind": kind,
        "execution": execution,
        "started_by": started_by,
        "image_commit": image_commit,
        "started_at_utc": started.isoformat(timespec="seconds"),
        "finished_at_utc": finished.isoformat(timespec="seconds"),
        "wall_seconds": repr(cost.wall_seconds),
        "cpu": str(config.cpu),
        "memory_gib": str(config.memory_gib),
        "vcpu_seconds": repr(cost.vcpu_seconds),
        "gib_seconds": repr(cost.gib_seconds),
        "cost_usd": repr(cost.cost_usd),
        "max_memory_fraction": fraction,
        "max_memory_gib": memory,
        "state_bytes": "" if state_bytes is None else str(state_bytes),
        "outcome": outcome,
    }


# ---------------------------------------------------------------- v2: Vertex AI custom jobs

SECONDS_PER_HOUR = 3600.0
COST_BASIS = (
    "computed: wall_seconds / 3600 x usd_per_hour of the machine type and its accelerators "
    "(not the bill)"
)
# The accelerator columns of a job on a machine type without one (v2-s1-m2).
NO_ACCELERATOR = "none"
JOB_STATE_PREFIX = "JOB_STATE_"
MILESTONE_LABEL = "milestone"
# The environment variables of a v2 job (hmrec.v2_runtime, hmrec.paths) read back from its
# description. Written out here, not imported: this module stays at the bottom layer.
THREADS_ENV = "HMREC_V2_THREADS"
MACHINE_TYPE_ENV = "HMREC_V2_MACHINE_TYPE"
IMAGE_DIGEST_ENV = "HMREC_IMAGE_DIGEST"
STATE_ROOT_ENV = "HMREC_PIPELINE_STATE_ROOT"
# A state root of a v2 job is /gcs/<bucket>/<key>: the key starts after three parts.
GCS_MOUNT_PARTS = 3
# Vertex AI gives times with up to nine digits after the second; Python reads six.
FRACTION = re.compile(r"(\.\d{6})\d+")

V2_JOB_COLUMNS: tuple[str, ...] = (
    "label",
    "kind",
    "job_id",
    "display_name",
    "milestone",
    "machine_type",
    "accelerator",
    "accelerator_count",
    "thread_setting",
    "image_digest",
    "state_root",
    "created_at_utc",
    "started_at_utc",
    "finished_at_utc",
    "wall_seconds",
    "usd_per_hour",
    "prices_read_on",
    "cost_usd",
    "cost_basis",
    "outcome",
)
# smoke: a smoke test; tick: a tick of the weekly pipeline; batch: a batch job that is
# not a tick (v2-s1-m1: the generation and the diagnosis of the D weeks); pipeline-task: a
# task of a Vertex AI pipeline run, which is a custom job; pipeline-run: the run itself, whose
# row holds the run's fee (stage 6, v2-s6-m0).
V2_JOB_KINDS = ("smoke", "tick", "batch", "pipeline-task", "pipeline-run")
PIPELINE_TASK_KIND = "pipeline-task"
PIPELINE_RUN_KIND = "pipeline-run"
PIPELINE_STATE_PREFIX = "PIPELINE_STATE_"
# The machine type column of a pipeline run's row: the run has no machine of its own here; its
# tasks' custom jobs have their own rows.
PIPELINE_RUN_MACHINE = "pipeline run"
PIPELINE_FEE_BASIS = "the run execution fee of Vertex AI Pipelines, per run (not the bill)"


@dataclass(frozen=True)
class MachinePrice:
    """The price of one machine type (configs/v2/cloud.yaml).

    Attributes:
        usd_per_hour: List price of one hour of the machine type; None until read.
        how_read: How the number was read from the pricing page; None until read.
    """

    usd_per_hour: float | None
    how_read: str | None


@dataclass(frozen=True)
class PipelineRunFee:
    """The fee of one Vertex AI pipeline run (configs/v2/cloud.yaml, v2-s6-m0).

    Attributes:
        usd_per_run: The list fee of one run.
        read_on: The date it was read from the pricing page.
        how_read: How the number was read.
    """

    usd_per_run: float
    read_on: date
    how_read: str


@dataclass(frozen=True)
class V2CloudConfig:
    """configs/v2/cloud.yaml.

    Attributes:
        read_on: The date the prices were read; None means "not read yet".
        source: Where they are read.
        prices: Machine type -> its price.
        accelerators: Accelerator type (e.g. "NVIDIA_TESLA_T4") -> its price per
            accelerator and hour (v2-s1-m2); empty when the file has none.
        pipeline_run_fee: The fee of one Vertex AI pipeline run (v2-s6-m0); None when the
            file has none.
    """

    read_on: date | None
    source: str
    prices: Mapping[str, MachinePrice]
    accelerators: Mapping[str, MachinePrice]
    pipeline_run_fee: PipelineRunFee | None = None


def parse_pipeline_run_fee(raw: Mapping[str, Any]) -> PipelineRunFee:
    """The block pipeline_run_fee of the prices.

    Raises:
        ValueError: If a key is missing or unknown, or a value is malformed.
    """
    where = "v2 cloud.prices.pipeline_run_fee"
    check_keys(raw, {"usd_per_run", "read_on", "how_read"}, where)
    fee = get_float(raw, "usd_per_run", where)
    require_positive(fee, f"{where}.usd_per_run")
    read_on = raw["read_on"]
    if not isinstance(read_on, date) or isinstance(read_on, datetime):
        raise ValueError(f"{where}.read_on: a date YYYY-MM-DD, got {read_on!r}")
    return PipelineRunFee(fee, read_on, get_str(raw, "how_read", where))


def parse_machine_price(name: str, raw: Mapping[str, Any], read: bool) -> MachinePrice:
    """One machine type of the prices; null values only while nothing is read.

    Raises:
        ValueError: If a key is missing or unknown; if a price is given before
            the date it was read, or missing after it; if a price is not positive.
    """
    where = f"v2 cloud.prices.machine_types.{name}"
    check_keys(raw, {"usd_per_hour", "how_read"}, where)
    if not read:
        if raw["usd_per_hour"] is not None or raw["how_read"] is not None:
            raise ValueError(f"{where}: a price without the date it was read (prices.read_on)")
        return MachinePrice(None, None)
    price = get_float(raw, "usd_per_hour", where)
    require_positive(price, f"{where}.usd_per_hour")
    return MachinePrice(price, get_str(raw, "how_read", where))


def parse_v2_cloud_config(raw: Mapping[str, Any]) -> V2CloudConfig:
    """Build a V2CloudConfig from the parsed YAML.

    Raises:
        ValueError: If a key is missing or unknown, or a value is malformed.
    """
    check_keys(raw, {"prices"}, "v2 cloud")
    prices = get_mapping(raw, "prices", "v2 cloud")
    # "accelerators" (v2-s1-m2) and "pipeline_run_fee" (v2-s6-m0) may be left out.
    optional = {"accelerators", "pipeline_run_fee"} & set(prices)
    keys = {"read_on", "source", "machine_types"} | optional
    check_keys(prices, keys, "v2 cloud.prices")
    read_on = prices["read_on"]
    if read_on is not None and (not isinstance(read_on, date) or isinstance(read_on, datetime)):
        raise ValueError(f"v2 cloud.prices.read_on: a date YYYY-MM-DD or null, got {read_on!r}")
    machines = get_mapping(prices, "machine_types", "v2 cloud.prices")
    accelerators = (
        get_mapping(prices, "accelerators", "v2 cloud.prices") if "accelerators" in prices else {}
    )
    read = read_on is not None
    return V2CloudConfig(
        read_on=read_on,
        source=get_str(prices, "source", "v2 cloud.prices"),
        prices={
            str(name): parse_machine_price(
                str(name), get_mapping(machines, name, "machine_types"), read
            )
            for name in machines
        },
        accelerators={
            str(name): parse_machine_price(
                str(name), get_mapping(accelerators, name, "accelerators"), read
            )
            for name in accelerators
        },
        pipeline_run_fee=(
            parse_pipeline_run_fee(get_mapping(prices, "pipeline_run_fee", "v2 cloud.prices"))
            if "pipeline_run_fee" in prices
            else None
        ),
    )


def load_v2_cloud_config(path: Path) -> V2CloudConfig:
    """Read configs/v2/cloud.yaml."""
    return parse_v2_cloud_config(load_yaml(path))


@dataclass(frozen=True)
class V2Job:
    """What the description of a finished v2 job says (nothing private).

    Attributes:
        job_id: The number at the end of the job's resource name.
        display_name: The job's display name.
        state: E.g. "succeeded", "failed", "cancelled".
        milestone: The job's milestone label, e.g. "v2-s1-m0".
        machine_type: The machine type of its worker pool.
        accelerator: The accelerator type of the worker pool, or "none".
        accelerator_count: How many accelerators (0 without one).
        thread_setting: HMREC_V2_THREADS of the job.
        image_digest: HMREC_IMAGE_DIGEST of the job.
        state_root: The key of its state root below the bucket, e.g. "states/bench-16".
        created: When the job was created.
        started: When it started running; None if it never did.
        finished: When it ended; None if it has not.
    """

    job_id: str
    display_name: str
    state: str
    milestone: str
    machine_type: str
    accelerator: str
    accelerator_count: int
    thread_setting: str
    image_digest: str
    state_root: str
    created: datetime
    started: datetime | None
    finished: datetime | None


def parse_api_time(text: str) -> datetime:
    """A time as the Vertex AI API gives it, e.g. "2026-12-02T09:00:01.123456789Z"."""
    return datetime.fromisoformat(FRACTION.sub(r"\1", text).replace("Z", "+00:00"))


def _optional_time(raw: Mapping[str, Any], key: str) -> datetime | None:
    """raw[key] as a time, or None if the description does not have it."""
    value = raw.get(key)
    return None if value in (None, "") else parse_api_time(str(value))


def state_root_key(mount_path: str) -> str:
    """The key of a state root below its bucket: "/gcs/<bucket>/states/x" -> "states/x".

    Raises:
        ValueError: If the path is not below /gcs/<bucket>/.
    """
    parts = PurePosixPath(mount_path).parts
    if len(parts) <= GCS_MOUNT_PARTS or parts[:2] != ("/", "gcs"):
        raise ValueError(f"a v2 state root is /gcs/<bucket>/<key>, got {mount_path!r}")
    return "/".join(parts[GCS_MOUNT_PARTS:])


def v2_job_from_description(raw: Mapping[str, Any]) -> V2Job:
    """Read a v2 job from its description (`gcloud ai custom-jobs describe --format json`).

    Raises:
        ValueError: If the job has not one worker pool, or lacks the environment
            variables or the milestone label every v2 job has.
        KeyError: If the description lacks a field every job has.
    """
    pools = raw["jobSpec"]["workerPoolSpecs"]
    if len(pools) != 1:
        raise ValueError(f"a v2 job has one worker pool, this one has {len(pools)}")
    environment = {item["name"]: item["value"] for item in pools[0]["containerSpec"].get("env", [])}
    missing = [
        name
        for name in (THREADS_ENV, MACHINE_TYPE_ENV, IMAGE_DIGEST_ENV, STATE_ROOT_ENV)
        if name not in environment
    ]
    labels = raw.get("labels", {})
    if missing or MILESTONE_LABEL not in labels:
        raise ValueError(
            f"not a v2 job: missing environment variables {missing}, labels {sorted(labels)}"
        )
    return V2Job(
        job_id=str(raw["name"]).rsplit("/", 1)[-1],
        display_name=str(raw["displayName"]),
        state=str(raw["state"]).removeprefix(JOB_STATE_PREFIX).lower(),
        milestone=str(labels[MILESTONE_LABEL]),
        machine_type=str(pools[0]["machineSpec"]["machineType"]),
        accelerator=str(pools[0]["machineSpec"].get("acceleratorType") or NO_ACCELERATOR),
        accelerator_count=int(pools[0]["machineSpec"].get("acceleratorCount") or 0),
        thread_setting=environment[THREADS_ENV],
        image_digest=environment[IMAGE_DIGEST_ENV],
        state_root=state_root_key(environment[STATE_ROOT_ENV]),
        created=parse_api_time(str(raw["createTime"])),
        started=_optional_time(raw, "startTime"),
        finished=_optional_time(raw, "endTime"),
    )


def v2_job_row(label: str, kind: str, job: V2Job, config: V2CloudConfig) -> dict[str, str]:
    """One row of results/v2_s<n>_m<n>/jobs.csv: the job and what it cost.

    Example: 1,800 s on a machine type of 0.80 USD per hour = 0.5 h x 0.80 = 0.40 USD.
    A job with accelerators pays their price too: one T4 at 0.40 USD per hour on a
    machine type of 0.44 USD per hour is 0.84 USD per hour (v2-s1-m2).
    A job that never started has a run time of 0 s.

    Args:
        label: What ran, e.g. "smoke test" or "V1, c4-highcpu-16, 16 threads".
        kind: "smoke", "tick" or "batch" (V2_JOB_KINDS).
        job: The job's description (v2_job_from_description).
        config: configs/v2/cloud.yaml.

    Raises:
        ValueError: If the kind is unknown, the job has not ended, the prices are
            not read yet, or the machine type or its accelerator has no price.
    """
    if kind not in V2_JOB_KINDS:
        raise ValueError(f"kind must be one of {V2_JOB_KINDS}, got {kind!r}")
    if kind == PIPELINE_RUN_KIND:
        raise ValueError("a pipeline run is not a custom job: its row is v2_pipeline_run_row's")
    if job.finished is None:
        raise ValueError(f"job {job.job_id} has not ended ({job.state}); record it when it has")
    if config.read_on is None:
        raise ValueError("configs/v2/cloud.yaml: the prices are not read yet (prices.read_on)")
    price = config.prices.get(job.machine_type)
    if price is None or price.usd_per_hour is None:
        raise ValueError(f"configs/v2/cloud.yaml has no price for {job.machine_type!r}")
    usd_per_hour = price.usd_per_hour
    if job.accelerator_count > 0:
        accelerator = config.accelerators.get(job.accelerator)
        if accelerator is None or accelerator.usd_per_hour is None:
            raise ValueError(f"configs/v2/cloud.yaml has no price for {job.accelerator!r}")
        usd_per_hour += job.accelerator_count * accelerator.usd_per_hour
    seconds = 0.0 if job.started is None else (job.finished - job.started).total_seconds()
    if seconds < 0:
        raise ValueError(f"job {job.job_id} ended before it started")
    return {
        "label": label,
        "kind": kind,
        "job_id": job.job_id,
        "display_name": job.display_name,
        "milestone": job.milestone,
        "machine_type": job.machine_type,
        "accelerator": job.accelerator,
        "accelerator_count": str(job.accelerator_count),
        "thread_setting": job.thread_setting,
        "image_digest": job.image_digest,
        "state_root": job.state_root,
        "created_at_utc": job.created.isoformat(timespec="seconds"),
        "started_at_utc": "" if job.started is None else job.started.isoformat(timespec="seconds"),
        "finished_at_utc": job.finished.isoformat(timespec="seconds"),
        "wall_seconds": repr(seconds),
        "usd_per_hour": repr(usd_per_hour),
        "prices_read_on": config.read_on.isoformat(),
        "cost_usd": repr(seconds / SECONDS_PER_HOUR * usd_per_hour),
        "cost_basis": COST_BASIS,
        "outcome": job.state,
    }


def v2_pipeline_run_row(
    label: str, raw: Mapping[str, Any], config: V2CloudConfig
) -> dict[str, str]:
    """One row of jobs.csv for a pipeline run: its fee (stage 6, v2-s6-m0).

    The run's tasks are custom jobs with rows of their own (kind "pipeline-task"); this row
    holds what the run adds: the fee per run of configs/v2/cloud.yaml. Its machine columns
    say "pipeline run", and its wall time is the run's, from start to end.

    Args:
        label: What ran, e.g. "trial, by hand, fail=true".
        raw: The run's description (pipelineJobs.get, as infra/operate.sh v2-pipeline-describe
            json prints it).
        config: configs/v2/cloud.yaml.

    Raises:
        ValueError: If the run has not ended, lacks the labels of a v2 run, or the file has
            no pipeline fee.
        KeyError: If the description lacks a field every run has.
    """
    fee = config.pipeline_run_fee
    if fee is None:
        raise ValueError("configs/v2/cloud.yaml has no pipeline_run_fee")
    labels = raw.get("labels", {})
    missing = sorted({MILESTONE_LABEL, "state", "folder"} - set(labels))
    if missing:
        raise ValueError(f"not a v2 pipeline run: missing labels {missing}")
    finished = _optional_time(raw, "endTime")
    if finished is None:
        raise ValueError(
            f"run {raw['name']} has not ended ({raw.get('state')}); record it when it has"
        )
    started = _optional_time(raw, "startTime")
    seconds = 0.0 if started is None else (finished - started).total_seconds()
    return {
        "label": label,
        "kind": PIPELINE_RUN_KIND,
        "job_id": str(raw["name"]).rsplit("/", 1)[-1],
        "display_name": str(raw["displayName"]),
        "milestone": str(labels[MILESTONE_LABEL]),
        "machine_type": PIPELINE_RUN_MACHINE,
        "accelerator": NO_ACCELERATOR,
        "accelerator_count": "0",
        "thread_setting": "",
        "image_digest": "",
        "state_root": f"{labels['folder']}/{labels['state']}",
        "created_at_utc": parse_api_time(str(raw["createTime"])).isoformat(timespec="seconds"),
        "started_at_utc": "" if started is None else started.isoformat(timespec="seconds"),
        "finished_at_utc": finished.isoformat(timespec="seconds"),
        "wall_seconds": repr(seconds),
        "usd_per_hour": "",
        "prices_read_on": fee.read_on.isoformat(),
        "cost_usd": repr(fee.usd_per_run),
        "cost_basis": PIPELINE_FEE_BASIS,
        "outcome": str(raw["state"]).removeprefix(PIPELINE_STATE_PREFIX).lower(),
    }
