r"""CLI for v2-s3-m2: one run of the pre-ranker's lock and panels (a v2 job; LightGBM side).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s3m1-search \
        --milestone v2-s3-m2 --name s3m2-<run> --part <run> -- \
        python scripts/v2_prerank_panels.py --run <run>

The run must be one m2's plan names as runnable now (hmrec.preranking.panel_plan.resolve over
the state's tables, configs/v2/prerank_panels.yaml and, for the panels, the lock in the image):

    m2-final-A       run A's models of v2-s3-m1 scored at 50 trees on every candidate of F1-F4
                     (hmrec.preranking.lgb_search.run_final_lgb)
    m2-depth{d}-A    A trained again at the depth the rule chose (hmrec.preranking.lgb_search)
    m2-panels        the top-300 panels of F1-F4 from the lock (hmrec.preranking.lgb_panels)

Runs once per job (hmrec.job_once), from committed code; a run that stopped is resumed by its
job again (a committed week is not computed again). Reads label sets of F weeks only, each read
recorded first in label_access_{run}.csv.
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
from hmrec.preranking.lgb_panels import run_panels  # noqa: E402
from hmrec.preranking.lgb_search import run_final_lgb, run_lgb  # noqa: E402
from hmrec.preranking.panel_context import panel_status, start_panel_job  # noqa: E402
from hmrec.preranking.panel_plan import DEPTH_STAGE, FINAL_STAGE  # noqa: E402
from hmrec.preranking.prerank_lock import load_prerank_lock  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_prerank_panels")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One run of the pre-ranker's lock (v2-s3-m2).")
    parser.add_argument("--run", required=True, help="the run's name (the job's part)")
    return parser.parse_args()


def run_job(name: str) -> int:
    """Start the run m2's plan names runnable now; return 0.

    Raises:
        ValueError: If m2 stopped (a gate failed) or the run is not runnable now.
    """
    project = get_paths()
    run, panel = start_panel_job(project, os.environ, name, Path(__file__).name)
    status = panel_status(run, panel)
    if status.stopped:
        raise ValueError(f"v2-s3-m2 stopped: {status.stopped}")
    spec = status.runnable_run(name)
    LOGGER.info("run %s (%s): %s", spec.name, spec.stage, spec.config)
    if spec.stage == FINAL_STAGE:
        run_final_lgb(run, spec, status.source)
    elif spec.stage == DEPTH_STAGE:
        run_lgb(run, spec)
    else:
        lock = load_prerank_lock(project.prerank_lock_file)
        assert lock is not None  # the plan names the panels only once the lock exists
        run_panels(run, spec, lock)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.run)
    )


if __name__ == "__main__":
    sys.exit(main())
