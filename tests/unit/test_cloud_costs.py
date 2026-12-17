"""Tests for hmrec.cloud_costs: the cost of an execution from its run time.

The expected values are computed by hand from the prices of configs/m13_cloud.yaml:
one second at 6 vCPU and 24 GiB costs 6 x 0.000018 + 24 x 0.000002 = 0.000156 USD.

v2: a job of 1,800.5 s on a machine type of 0.80 USD per hour (a made-up price, not the
one of the repository) costs 1,800.5 / 3,600 x 0.80 USD.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from hmrec.cloud_costs import (
    COST_BASIS,
    EXECUTION_COLUMNS,
    V2_JOB_COLUMNS,
    CloudConfig,
    execution_cost,
    execution_row,
    load_cloud_config,
    load_v2_cloud_config,
    parse_api_time,
    parse_cloud_config,
    parse_v2_cloud_config,
    state_root_key,
    v2_job_from_description,
    v2_job_row,
    v2_pipeline_run_row,
)
from hmrec.v2_runtime import load_v2_runtime_config

REPO = Path(__file__).resolve().parents[2]
CONFIG = CloudConfig(6, 24, 0.000018, 0.000002)
START = datetime(2026, 11, 22, 9, 0, 0, tzinfo=UTC)


def test_the_config_file_holds_the_shape_of_decision_d10_and_the_tier_1_prices() -> None:
    assert load_cloud_config(REPO / "configs" / "m13_cloud.yaml") == CONFIG


def test_cost_of_a_quarter_of_an_hour() -> None:
    # 900 s: 5,400 vCPU-s and 21,600 GiB-s; 5,400 x 0.000018 + 21,600 x 0.000002 = 0.1404.
    cost = execution_cost(START, START + timedelta(seconds=900), CONFIG)
    assert (cost.wall_seconds, cost.vcpu_seconds, cost.gib_seconds) == (900.0, 5400.0, 21600.0)
    assert cost.cost_usd == pytest.approx(0.1404)
    # Nothing ran, nothing is billed.
    assert execution_cost(START, START, CONFIG).cost_usd == 0.0


def test_times_need_a_timezone_and_an_order() -> None:
    with pytest.raises(ValueError, match="need a timezone"):
        execution_cost(datetime(2026, 11, 22, 9, 0, 0), START, CONFIG)
    with pytest.raises(ValueError, match="before it started"):
        execution_cost(START, START - timedelta(seconds=1), CONFIG)


def test_a_row_has_the_tables_columns_and_the_memory_in_gib() -> None:
    row = execution_row(
        label="V1",
        kind="eval",
        execution="job-abcde",
        started_by="scheduler",
        image_commit="a" * 40,
        started=START,
        finished=START + timedelta(seconds=1000),
        max_memory_fraction=0.25,
        state_bytes=2_600_000_000,
        outcome="succeeded",
        config=CONFIG,
    )
    assert tuple(row) == EXECUTION_COLUMNS
    assert row["started_at_utc"] == "2026-11-22T09:00:00+00:00"
    assert float(row["wall_seconds"]) == 1000.0
    assert float(row["cost_usd"]) == pytest.approx(0.156)
    # A quarter of 24 GiB.
    assert (row["max_memory_fraction"], row["max_memory_gib"]) == ("0.25", "6.0")
    # What was not measured stays empty; it is not written as zero.
    unmeasured = execution_row(
        "smoke test",
        "smoke",
        "job-fghij",
        "operator",
        "a" * 40,
        START,
        START,
        None,
        None,
        "succeeded",
        CONFIG,
    )
    assert unmeasured["max_memory_gib"] == "" and unmeasured["state_bytes"] == ""


def test_a_config_with_an_unknown_key_or_a_zero_is_refused() -> None:
    good = {
        "job": {"cpu": 6, "memory_gib": 24},
        "prices": {"usd_per_vcpu_second": 0.000018, "usd_per_gib_second": 0.000002},
    }
    assert parse_cloud_config(good) == CONFIG
    with pytest.raises(ValueError):
        parse_cloud_config({**good, "region": "somewhere"})
    with pytest.raises(ValueError, match="must be > 0"):
        parse_cloud_config({**good, "job": {"cpu": 0, "memory_gib": 24}})


# ---------------------------------------------------------------- v2: Vertex AI custom jobs


REPO_V2_CLOUD = Path(__file__).resolve().parents[2] / "configs" / "v2" / "cloud.yaml"
READ_PRICES = {
    "prices": {
        "read_on": datetime(2026, 12, 2).date(),
        "source": "the pricing page",
        "machine_types": {"c4-highcpu-16": {"usd_per_hour": 0.8, "how_read": "the table"}},
    }
}
UNREAD_PRICES = {
    "prices": {
        "read_on": None,
        "source": "the pricing page",
        "machine_types": {"c4-highcpu-16": {"usd_per_hour": None, "how_read": None}},
    }
}


def _description(**changes: object) -> dict:
    """A finished v2 job as `gcloud ai custom-jobs describe --format json` describes it."""
    environment = [
        {"name": "HMREC_PIPELINE_INPUTS_ROOT", "value": "/gcs/private-bucket/inputs"},
        {"name": "HMREC_PIPELINE_STATE_ROOT", "value": "/gcs/private-bucket/states/bench-16"},
        {"name": "HMREC_IMAGE_DIGEST", "value": "sha256:" + "a1" * 32},
        {"name": "HMREC_V2_MACHINE_TYPE", "value": "c4-highcpu-16"},
        {"name": "HMREC_V2_THREADS", "value": "16"},
    ]
    description = {
        "name": "projects/123456789/locations/us-central1/customJobs/987654321",
        "displayName": "v2-s1-m0-bench-16-v1",
        "state": "JOB_STATE_SUCCEEDED",
        "labels": {"milestone": "v2-s1-m0", "state": "bench-16"},
        "createTime": "2026-12-02T09:00:00.123456789Z",
        "startTime": "2026-12-02T09:02:00Z",
        "endTime": "2026-12-02T09:32:00.5Z",
        "jobSpec": {
            "workerPoolSpecs": [
                {
                    "machineSpec": {"machineType": "c4-highcpu-16"},
                    "replicaCount": "1",
                    "containerSpec": {
                        "imageUri": "region-docker.pkg.dev/p/r/i@sha256:x",
                        "env": environment,
                    },
                }
            ]
        },
    }
    description.update(changes)
    return description


def test_the_v2_prices_of_the_repository_were_read_with_their_date() -> None:
    # Read in phase 2 of v2-s1-m0 (configs/v2/cloud.yaml says how): every machine type
    # of configs/v2/runtime.yaml has a positive price and the way it was read.
    config = load_v2_cloud_config(REPO_V2_CLOUD)
    assert config.read_on == datetime(2026, 12, 2).date()
    assert sorted(config.prices) == ["c4-highcpu-16", "c4-highcpu-24", "n1-standard-8"]
    for price in [*config.prices.values(), *config.accelerators.values()]:
        assert price.usd_per_hour is not None and price.usd_per_hour > 0
        assert price.how_read
    # The GPU profile (v2-s1-m2): the training prices of n1-standard-8 and of one T4, and
    # every accelerator of configs/v2/runtime.yaml has a price.
    assert config.prices["n1-standard-8"].usd_per_hour == 0.4369977
    assert config.accelerators["NVIDIA_TESLA_T4"].usd_per_hour == 0.4025
    machines = load_v2_runtime_config().machine_types.values()
    needed = {machine.accelerator.type for machine in machines if machine.accelerator is not None}
    assert needed <= set(config.accelerators)
    assert {machine.name for machine in machines} <= set(config.prices)


def test_a_price_needs_the_date_it_was_read_and_a_date_needs_every_price() -> None:
    unread = {"prices": {**READ_PRICES["prices"], "read_on": None}}
    with pytest.raises(ValueError, match="without the date it was read"):
        parse_v2_cloud_config(unread)
    missing = {
        "prices": {
            **READ_PRICES["prices"],
            "machine_types": {"c4-highcpu-16": {"usd_per_hour": None, "how_read": None}},
        }
    }
    with pytest.raises(ValueError, match="expected a number"):
        parse_v2_cloud_config(missing)


def test_a_v2_job_is_read_from_its_description_without_anything_private() -> None:
    job = v2_job_from_description(_description())
    assert (job.job_id, job.milestone, job.state) == ("987654321", "v2-s1-m0", "succeeded")
    assert (job.machine_type, job.thread_setting) == ("c4-highcpu-16", "16")
    # The state root by its key below the bucket: the bucket's name is not kept.
    assert job.state_root == "states/bench-16"
    assert job.created == datetime(2026, 12, 2, 9, 0, 0, 123456, tzinfo=UTC)
    row = v2_job_row("V1, 16 threads", "tick", job, parse_v2_cloud_config(READ_PRICES))
    assert tuple(row) == V2_JOB_COLUMNS
    text = ",".join(row.values())
    assert "private-bucket" not in text and "123456789/" not in text and "pkg.dev" not in text


def test_the_cost_is_the_run_time_times_the_price_per_hour() -> None:
    job = v2_job_from_description(_description())
    row = v2_job_row("V1", "tick", job, parse_v2_cloud_config(READ_PRICES))
    # From the start (09:02:00) to the end (09:32:00.5): 1,800.5 s = 0.50014 h x 0.80 USD.
    assert float(row["wall_seconds"]) == 1800.5
    assert float(row["cost_usd"]) == pytest.approx(1800.5 / 3600 * 0.8)
    assert row["cost_basis"] == COST_BASIS and row["prices_read_on"] == "2026-12-02"
    never_started = v2_job_from_description(_description(startTime=None, state="JOB_STATE_FAILED"))
    row = v2_job_row("V1", "tick", never_started, parse_v2_cloud_config(READ_PRICES))
    assert (row["wall_seconds"], row["cost_usd"], row["outcome"]) == ("0.0", "0.0", "failed")


def test_a_job_is_recorded_only_when_it_ended_and_the_prices_were_read() -> None:
    running = v2_job_from_description(_description(endTime=None, state="JOB_STATE_RUNNING"))
    with pytest.raises(ValueError, match="has not ended"):
        v2_job_row("V1", "tick", running, parse_v2_cloud_config(READ_PRICES))
    job = v2_job_from_description(_description())
    with pytest.raises(ValueError, match="not read yet"):
        v2_job_row("V1", "tick", job, parse_v2_cloud_config(UNREAD_PRICES))
    with pytest.raises(ValueError, match="kind must be one of"):
        v2_job_row("V1", "replay", job, parse_v2_cloud_config(READ_PRICES))
    # A batch job that is not a tick (v2-s1-m1, parts B and C) has a kind of its own.
    assert v2_job_row("part B", "batch", job, parse_v2_cloud_config(READ_PRICES))["kind"] == "batch"
    other = v2_job_from_description(
        _description(
            jobSpec={
                "workerPoolSpecs": [
                    {
                        **_description()["jobSpec"]["workerPoolSpecs"][0],
                        "machineSpec": {"machineType": "n2-standard-8"},
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="no price for 'n2-standard-8'"):
        v2_job_row("V1", "tick", other, parse_v2_cloud_config(READ_PRICES))


def test_a_gpu_job_pays_its_machine_type_and_its_accelerators() -> None:
    gpu_prices = {
        "prices": {
            **READ_PRICES["prices"],
            "machine_types": {"n1-standard-8": {"usd_per_hour": 0.44, "how_read": "a"}},
            "accelerators": {"NVIDIA_TESLA_T4": {"usd_per_hour": 0.4, "how_read": "b"}},
        }
    }
    pool = _description()["jobSpec"]["workerPoolSpecs"][0]
    spec = {
        "machineType": "n1-standard-8",
        "acceleratorType": "NVIDIA_TESLA_T4",
        "acceleratorCount": 1,
    }
    job = v2_job_from_description(
        _description(jobSpec={"workerPoolSpecs": [{**pool, "machineSpec": spec}]})
    )
    assert (job.accelerator, job.accelerator_count) == ("NVIDIA_TESLA_T4", 1)
    row = v2_job_row("smoke", "smoke", job, parse_v2_cloud_config(gpu_prices))
    # 1,800.5 s x (0.44 + 1 x 0.40) USD per hour.
    assert float(row["usd_per_hour"]) == pytest.approx(0.84)
    assert float(row["cost_usd"]) == pytest.approx(1800.5 / 3600 * 0.84)
    assert (row["accelerator"], row["accelerator_count"]) == ("NVIDIA_TESLA_T4", "1")
    # A CPU job records no accelerator; an accelerator without a price is refused.
    cpu = v2_job_row(
        "V1", "tick", v2_job_from_description(_description()), parse_v2_cloud_config(READ_PRICES)
    )
    assert (cpu["accelerator"], cpu["accelerator_count"]) == ("none", "0")
    unpriced = {"prices": {**gpu_prices["prices"], "accelerators": {}}}
    with pytest.raises(ValueError, match="no price for 'NVIDIA_TESLA_T4'"):
        v2_job_row("smoke", "smoke", job, parse_v2_cloud_config(unpriced))


def test_a_job_that_is_not_a_v2_job_is_refused() -> None:
    with pytest.raises(ValueError, match="not a v2 job"):
        v2_job_from_description(_description(labels={}))
    with pytest.raises(ValueError, match=r"/gcs/<bucket>/<key>"):
        state_root_key("/mnt/hmrec/pipeline")
    assert parse_api_time("2026-12-02T09:00:00Z") == datetime(2026, 12, 2, 9, tzinfo=UTC)


# ---------------------------------------------------------------- stage 6: pipeline runs (v2-s6-m0)

FEE_PRICES = {
    "prices": {
        **READ_PRICES["prices"],
        "pipeline_run_fee": {
            "usd_per_run": 0.03,
            "read_on": datetime(2026, 12, 17).date(),
            "how_read": "the page's section Vertex AI Pipelines",
        },
    }
}


def _pipeline_run(**changes: object) -> dict:
    """A finished pipeline run as pipelineJobs.get describes it (its names masked)."""
    run = {
        "name": "projects/<number>/locations/us-central1/pipelineJobs/trial-20261218100000",
        "displayName": "s6m0-trial-hand-fail",
        "state": "PIPELINE_STATE_FAILED",
        "labels": {"milestone": "v2-s6-m0", "state": "s6m0-trial-hand", "folder": "scratch"},
        "createTime": "2026-12-18T10:00:00.123Z",
        "startTime": "2026-12-18T10:00:30Z",
        "endTime": "2026-12-18T10:20:30Z",
    }
    run.update(changes)
    return run


def test_the_committed_v2_config_holds_the_pipeline_run_fee() -> None:
    config = load_v2_cloud_config(REPO / "configs" / "v2" / "cloud.yaml")
    assert config.pipeline_run_fee is not None
    assert config.pipeline_run_fee.usd_per_run == 0.03
    assert config.pipeline_run_fee.read_on.isoformat() == "2026-12-17"


def test_a_pipeline_run_row_holds_the_fee_and_nothing_private() -> None:
    row = v2_pipeline_run_row(
        "trial, by hand, fail=true", _pipeline_run(), parse_v2_cloud_config(FEE_PRICES)
    )
    assert tuple(row) == V2_JOB_COLUMNS
    assert row["kind"] == "pipeline-run"
    assert row["job_id"] == "trial-20261218100000"
    assert row["state_root"] == "scratch/s6m0-trial-hand"
    assert row["machine_type"] == "pipeline run"
    # From the start (10:00:30) to the end (10:20:30): 1,200 s; the fee is per run.
    assert float(row["wall_seconds"]) == 1200.0
    assert float(row["cost_usd"]) == 0.03
    assert (row["prices_read_on"], row["outcome"]) == ("2026-12-17", "failed")


def test_a_pipeline_run_is_recorded_only_when_it_ended_with_a_fee_and_v2_labels() -> None:
    with pytest.raises(ValueError, match="has not ended"):
        v2_pipeline_run_row("x", _pipeline_run(endTime=None), parse_v2_cloud_config(FEE_PRICES))
    with pytest.raises(ValueError, match="no pipeline_run_fee"):
        v2_pipeline_run_row("x", _pipeline_run(), parse_v2_cloud_config(READ_PRICES))
    with pytest.raises(ValueError, match="missing labels"):
        v2_pipeline_run_row("x", _pipeline_run(labels={}), parse_v2_cloud_config(FEE_PRICES))


def test_a_pipeline_task_is_a_custom_job_and_a_run_is_not() -> None:
    job = v2_job_from_description(_description())
    config = parse_v2_cloud_config(FEE_PRICES)
    assert v2_job_row("trial: cpu", "pipeline-task", job, config)["kind"] == "pipeline-task"
    with pytest.raises(ValueError, match="not a custom job"):
        v2_job_row("trial", "pipeline-run", job, config)


def test_a_malformed_fee_is_refused() -> None:
    bad = {"prices": {**FEE_PRICES["prices"], "pipeline_run_fee": {"usd_per_run": 0.03}}}
    with pytest.raises(ValueError):
        parse_v2_cloud_config(bad)
