"""CLI for v2-s4-m0: the pre-ranker's V models or the V panels (a CPU v2 job, LightGBM side).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s4m0-ranking \
        --milestone v2-s4-m0 --name s4m0-prerank-models --part prerank-models -- \
        python scripts/v2_rank_prerank.py --part prerank-models

prerank-models: F4's model trained again by the lock's configuration (its sha256 must equal the
lock's, or the job stops), then the models that predict V1-V4. prerank-panels (after the
models): the top-300 panels of V1-V4 with each pair's score and rank, checked, and their report
next to F1-F4's (hmrec.ranking.prerank_lgb). A committed target is not computed again, so the
same command resumes a run that stopped. Runs once per job (hmrec.job_once).

Exit code 0: every target is committed and the tables are written.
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
from hmrec.ranking.job import require_machine, start_ranking_job  # noqa: E402
from hmrec.ranking.prerank_lgb import run_models, run_panels  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_rank_prerank")
PARTS = ("prerank-models", "prerank-panels")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The pre-ranker's V models or panels.")
    parser.add_argument("--part", required=True, choices=PARTS, help="the job's part")
    return parser.parse_args()


def run_job(part: str) -> int:
    """The part's work; return 0."""
    run = start_ranking_job(get_paths(), os.environ, part, Path(__file__).name)
    require_machine(run, run.settings.machine, "cpu")
    LOGGER.info("run %s: %s; runtime %s", run.run_id, part, run.runtime.columns())
    if part == PARTS[0]:
        run_models(run)
    else:
        run_panels(run)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name,
                    lambda: run_job(args.part))  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
