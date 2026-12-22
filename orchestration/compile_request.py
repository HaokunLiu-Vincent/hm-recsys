"""Compile a pipeline of stage 6 into the body of a REST request (v2-s6-m0; docs/mlops_v2.md §3).

infra/operate.sh calls it in a temporary folder OUTSIDE the repository, and sends the body to
Vertex AI's REST API with the operator's token (no gcloud command creates a pipeline run):

    uv run --project orchestration python orchestration/compile_request.py trial \
        --config configs/v2/orchestrator_trial.yaml \
        --request <tmp>/request.json --out <tmp>/body.json

`request.json` holds what the run names in the cloud (the deployment of orchestration/trial.py,
the run's name, pipeline root, account, parameters and, for a schedule, its time). The body is
a pipelineJob, or a schedule that creates one pipelineJob. Neither file is ever written into
the repository: they hold the project's names (the advisor's answer 7 of 2026-12-17).

It prints one line: the sha256 of the compiled pipeline spec (a record may hold the hash).
"""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from drills import with_limits
from kfp import compiler
from probe import build_probe_pipeline
from tick import build_chains_pipeline, build_tick_pipeline
from trial import build_trial_pipeline, deployment_from

FAIL_SLOW = "PIPELINE_FAILURE_POLICY_FAIL_SLOW"
RUN_KEYS = {
    "name",
    "pipeline_root",
    "pipeline_service_account",
    "parameters",
    "project",
    "schedule_at",
    "commit",
    "limits",
}
# A schedule that has not started its one run by then ends: a missed time starts nothing later.
SCHEDULE_WINDOW = timedelta(minutes=30)


# The pipelines of stage 6, each built from its config: the trial (v2-s6-m0), the tick and the
# probe for m2's loop (v2-s6-m1), and the tick's chains alone, for one drill of m4 (v2-s6-m3).
BUILDERS = {
    "trial": build_trial_pipeline,
    "tick": build_tick_pipeline,
    "tick-chains": build_chains_pipeline,
    "probe": build_probe_pipeline,
}


def compiled_spec(pipeline: Any) -> dict[str, Any]:
    """Compile a pipeline and return its spec as a JSON object (in a temporary folder)."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "pipeline.yaml"
        compiler.Compiler().compile(pipeline, str(path))
        documents = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
    if len(documents) != 1:
        raise ValueError(f"expected one pipeline spec, got {len(documents)} documents")
    return documents[0]


def spec_sha256(spec: Mapping[str, Any]) -> str:
    """The sha256 of the spec's canonical JSON (sorted keys, no spaces)."""
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_labels(trial: Mapping[str, Any], state: str, milestone: str, commit: str) -> dict[str, str]:
    """The labels of a pipeline run: those infra/operate.sh filters on, and the commit.

    `commit` is the first 12 characters of the commit the spec was compiled from.
    """
    if re.fullmatch(r"[0-9a-f]{12}", commit) is None:
        raise ValueError(f"the commit label is 12 hex characters, got {commit!r}")
    folder, name = state.split("/", 1)
    return {
        "milestone": milestone,
        "state": name,
        "folder": folder,
        "pipeline": str(trial["pipeline"]),
        "commit": commit,
    }


def pipeline_job_body(
    spec: Mapping[str, Any],
    trial: Mapping[str, Any],
    deployment: Mapping[str, Any],
    run: Mapping[str, Any],
) -> dict[str, Any]:
    """The body of pipelineJobs.create: the spec, the run's root, account, parameters and labels.

    The failure policy is "slow": a failed task lets the tasks that do not depend on it finish
    (configs/v2/orchestrator_trial.yaml, failure_policy).
    """
    if trial["failure_policy"] != "slow":
        raise ValueError("the trial's failure policy is slow")
    return {
        "displayName": run["name"],
        "pipelineSpec": spec,
        "runtimeConfig": {
            "gcsOutputDirectory": run["pipeline_root"],
            "parameterValues": dict(run["parameters"]),
            "failurePolicy": FAIL_SLOW,
        },
        "serviceAccount": run["pipeline_service_account"],
        "labels": run_labels(trial, deployment["state"], deployment["milestone"], run["commit"]),
    }


def cron_at(moment: datetime) -> str:
    """A cron line that fires at that minute of every hour, with no time-zone prefix.

    Vertex AI refused "TZ=UTC 30 14 17 12 *" and then "TZ=UTC 32 * * * *" ("Invalid cron
    schedule", 2026-12-17), although its reference documents the prefix "TZ=" with a name of
    the IANA database; its examples name only America/New_York. An hourly cron fires exactly
    once in any 60 minutes whatever its time zone, so the schedule's window (SCHEDULE_WINDOW
    either side of the moment) and its most runs of 1 still start one run. Which zone Vertex AI
    takes without a prefix is read from the run's start time.
    """
    return f"{moment.minute} * * * *"


def schedule_body(job: Mapping[str, Any], run: Mapping[str, Any]) -> dict[str, Any]:
    """The body of schedules.create: ONE run of the job at `schedule_at`, at most one at a time."""
    moment = datetime.fromisoformat(str(run["schedule_at"])).astimezone(UTC)
    if moment <= datetime.now(UTC):
        raise ValueError(f"the schedule's time {moment.isoformat()} is not in the future")
    return {
        "displayName": f"{run['name']}-schedule",
        "cron": cron_at(moment),
        "startTime": (moment - SCHEDULE_WINDOW).isoformat().replace("+00:00", "Z"),
        "endTime": (moment + SCHEDULE_WINDOW).isoformat().replace("+00:00", "Z"),
        "maxRunCount": "1",
        "maxConcurrentRunCount": "1",
        "createPipelineJobRequest": {
            "parent": f"projects/{run['project']}/locations/{run['region']}",
            "pipelineJob": job,
        },
    }


def request_parts(raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split request.json into the deployment and the run; fail on an unknown key."""
    if set(raw) != {"deployment", "run"}:
        raise ValueError("request.json holds exactly 'deployment' and 'run'")
    run = dict(raw["run"])
    unknown = set(run) - RUN_KEYS - {"region"}
    if unknown:
        raise ValueError(f"unknown keys of run: {sorted(unknown)}")
    run["region"] = raw["deployment"]["region"]
    return dict(raw["deployment"]), run


def main() -> int:
    """Compile the named pipeline and write the request's body; print the spec's sha256."""
    parser = argparse.ArgumentParser(description="Compile a pipeline of stage 6 into a REST body")
    parser.add_argument("pipeline", choices=tuple(BUILDERS))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    deployment_raw, run = request_parts(json.loads(args.request.read_text(encoding="utf-8")))
    deployment = deployment_from(deployment_raw)
    if run.get("limits"):
        # Only the tick's config names drills; with_limits refuses any state but a drill's.
        config = with_limits(config, deployment.state_name, run["limits"])
    spec = compiled_spec(BUILDERS[args.pipeline](config, deployment))
    body = pipeline_job_body(spec, config, deployment_raw, run)
    if run.get("schedule_at"):
        body = schedule_body(body, run)
    # Mode "x": the body is written once into a new file of the caller's temporary folder.
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(body, file)
    sys.stdout.write(f"pipeline spec sha256 {spec_sha256(spec)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
