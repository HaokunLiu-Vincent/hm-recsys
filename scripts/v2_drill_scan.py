"""CLI for the two cloud parts of drill 9b (v2-s6-m4; docs/mlops_v2.md §15): v2 jobs on the CPU.

    bash infra/operate.sh v2-submit --digest sha256:<m4's own image> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s6m4-drill-9b-scan \
        --milestone v2-s6-m4 --name s6m4-drill-9b-scan -- \
        python scripts/v2_drill_scan.py --part scan

    --part scan         before the drill: what R12's update signals say of every kept checkpoint,
                        and which one the committed rule chooses (stale_scan.csv)
    --part agreement --drill-state s6m4-drill-9b
                        after it: how many customers got another Top-12 than in the smoke's K
                        release, per arm (stale_agreement.csv)

Both read kept states and write only the tables of this job's own state (hmrec.drills.cloud). No
label is read, no pipeline runs, nothing of the system is selected. Each runs once per job
(hmrec.job_once), from committed code.
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import argparse  # noqa: E402  (after the thread setup above, see comment)
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.drills.cloud import (  # noqa: E402
    AGREEMENT,
    PARTS,
    SCAN,
    CloudJob,
    run_agreement,
    run_part,
    run_scan,
    start,
)
from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Drill 9b: the checkpoint scan, the agreement.")
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--drill-state", default="", help="agreement: the drill's pipeline state")
    return parser.parse_args()


def work_of(args: argparse.Namespace, job: CloudJob) -> int:
    """The part the command names.

    Raises:
        ValueError: If --drill-state is missing for the agreement, or given for the scan.
    """
    if bool(args.drill_state) != (args.part == AGREEMENT):
        raise ValueError("--drill-state goes with --part agreement, and only with it")
    if args.part == SCAN:
        return run_part(job, SCAN, run_scan)
    return run_part(job, AGREEMENT, lambda one: run_agreement(one, args.drill_state))


def main() -> int:
    """Run one part, once per job."""
    args = parse_args()
    setup_logging(logging.INFO)
    job = start(get_paths(), os.environ)
    records = job.process.paths.job_records_dir
    return run_once(records, os.environ, Path(__file__).name, lambda: work_of(args, job))


if __name__ == "__main__":
    sys.exit(main())
