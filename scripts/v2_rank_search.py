"""CLI for v2-s4-m1: one part of the search of the LightGBM ranker (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s4m1-lgb \
        --milestone v2-s4-m1 --name s4m1-<part> --part <part> -- \
        python scripts/v2_rank_search.py --run <part>

A part is a run with its four targets, one target of S0 with its three seeds (S0-V1 ... S0-V4),
or the final job (final). The job runs the part only if the search's plan names it as runnable
now (hmrec.ranking.search_plan, from m1's state's tables); a part that stopped is resumed by its
job again: its committed targets are not computed again. The LightGBM side is imported inside
the job only. Runs once per job (hmrec.job_once), from committed code.

Exit code 0: the part's tables are written.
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
from hmrec.ranking.search_context import start_search_job  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_rank_search")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One part of the LightGBM ranker's search.")
    parser.add_argument("--run", required=True, help="the part's name (the job's part)")
    return parser.parse_args()


def run_job(name: str) -> int:
    """The part; return 0."""
    run = start_search_job(get_paths(), os.environ, name, Path(__file__).name)
    LOGGER.info("run %s: part %s; runtime %s", run.m0.run_id, name, run.m0.runtime.columns())
    from hmrec.ranking.lgb_search import run_search_part

    run_search_part(run, name)
    LOGGER.info("part %s finished", name)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name,
                    lambda: run_job(args.run))  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
