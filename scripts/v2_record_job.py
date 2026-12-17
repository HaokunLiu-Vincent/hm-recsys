"""CLI for v2: append one finished Vertex AI custom job to the jobs table of a milestone.

    bash infra/operate.sh v2-describe <job id> json | \
        uv run python scripts/v2_record_job.py --records v2_s1_m0 --label "smoke test" --kind smoke

A pipeline run of stage 6 (v2-s6-m0) is recorded the same way: each task is a custom job
(--kind pipeline-task, from `v2-describe <custom job> json`), and the run itself gets one row
for its fee (--kind pipeline-run, from `v2-pipeline-describe <run> json`).

The row (results/<records>/jobs.csv) is built from the job's own description:
its id, display name, milestone label, machine type, thread setting, image digest,
the key of its state root below the bucket, its times and its state. The cost is
COMPUTED from the run time and the price per hour of the machine type in
configs/v2/cloud.yaml (hmrec.cloud_costs): an estimate, not the bill. The row
holds no project, bucket or project number. A job is recorded once.
"""

import argparse
import json
import sys

from hmrec.cloud_costs import (
    PIPELINE_RUN_KIND,
    V2_JOB_COLUMNS,
    V2_JOB_KINDS,
    load_v2_cloud_config,
    v2_job_from_description,
    v2_job_row,
    v2_pipeline_run_row,
)
from hmrec.csv_records import append_row, read_rows
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths

LOGGER = get_logger("scripts.v2_record_job")
JOBS_TABLE = "jobs"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Record one finished v2 job and its cost.")
    parser.add_argument("--records", required=True, help="the milestone's folder, e.g. v2_s1_m0")
    parser.add_argument("--label", required=True, help="what ran, e.g. 'V1, 16 threads'")
    parser.add_argument("--kind", required=True, choices=V2_JOB_KINDS)
    return parser.parse_args()


def main() -> None:
    """Read the description from standard input, append the row, refuse a repeat."""
    args = parse_args()
    setup_logging()
    paths = get_paths()
    description = json.load(sys.stdin)
    config = load_v2_cloud_config(paths.v2_cloud_config_file)
    table = paths.v2_table_file(args.records, JOBS_TABLE)
    recorded = {row["job_id"] for row in read_rows(table, V2_JOB_COLUMNS)}
    if args.kind == PIPELINE_RUN_KIND:
        # A pipeline run (stage 6): its fee; its tasks are custom jobs with rows of their own.
        row = v2_pipeline_run_row(args.label, description, config)
        if row["job_id"] in recorded:
            raise ValueError(f"run {row['job_id']} is recorded already in {table}")
        table.parent.mkdir(parents=True, exist_ok=True)
        append_row(table, V2_JOB_COLUMNS, row)
        LOGGER.info(
            "%s (run %s): %s USD (the run's fee)", args.label, row["job_id"], row["cost_usd"]
        )
        return
    job = v2_job_from_description(description)
    if job.job_id in recorded:
        raise ValueError(f"job {job.job_id} is recorded already in {table}")
    row = v2_job_row(args.label, args.kind, job, config)
    table.parent.mkdir(parents=True, exist_ok=True)
    append_row(table, V2_JOB_COLUMNS, row)
    LOGGER.info(
        "%s (job %s, %s, %s threads): %.0f s, %.4f USD (computed); %s",
        args.label,
        job.job_id,
        job.machine_type,
        job.thread_setting,
        float(row["wall_seconds"]),
        float(row["cost_usd"]),
        table,
    )


if __name__ == "__main__":
    main()
