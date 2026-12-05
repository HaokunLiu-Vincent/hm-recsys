"""CLI for v2-s3-m0: the unit times of the COLD-MLP arm (a GPU or CPU v2 job; torch side).

    bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 \
        --threads all --timeout-minutes <limit> --state states/s3m0-prerank \
        --milestone v2-s3-m0 --name s3m0-timing-cold-gpu --part cold_mlp_gpu -- \
        python scripts/v2_prerank_cold_timing.py --arm cold_mlp_gpu

    (and --machine c4-highcpu-16 ... --part cold_mlp_cpu -- ... --arm cold_mlp_cpu)

After D1-D4's samples and F1's table are committed. cold_mlp_gpu: the COLD-MLP with the
reference repository's settings trained for the target F1 on D1-D4's samples (80 negatives per
positive, the base group, 5 epochs) on the T4, then F1's full table scored. cold_mlp_cpu: one
epoch on the CPU, for speed only. The seconds of reading, preparing, training and scoring, the
rows per second and the peaks go to timing_{arm}.csv (hmrec.preranking.cold_timing). Time
only: no recall is computed and no F label is read; the model is not kept. Runs once per job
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

from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.preranking.cold_timing import CPU_ARM, GPU_ARM, run_cold_timing  # noqa: E402
from hmrec.preranking.job import start_prerank_job  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_prerank_cold_timing")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The COLD-MLP arm's unit times (v2-s3-m0).")
    parser.add_argument("--arm", required=True, choices=[GPU_ARM, CPU_ARM], help="the run")
    return parser.parse_args()


def run_job(arm: str) -> int:
    """Time the arm; return 0."""
    run = start_prerank_job(get_paths(), os.environ, f"timing-{arm}", Path(__file__).name)
    row = run_cold_timing(run, arm)
    LOGGER.info("timing: %s", row)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.arm)
    )


if __name__ == "__main__":
    sys.exit(main())
