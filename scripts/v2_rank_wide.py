"""CLI for v2-s4-m0: the ranker's wide table of one panel week (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s4m0-ranking \
        --milestone v2-s4-m0 --name s4m0-wide-f1 --part wide-F1 -- \
        python scripts/v2_rank_wide.py --part wide-F1

The part is wide-<week> for F1-F4 and V1-V4 (a V week after its panel). The week's tables are
built once (v1's feature code with the history of 50, R1's, R8's and R10's week), then each
panel part is assembled, checked and written; the parts are committed with their record last
(hmrec.ranking.wide). No label is read. Up to three part jobs run side by side, each writing only
its own week's files and tables. Runs once per job (hmrec.job_once), from committed code.

Exit code 0: the week's wide table is committed.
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
from hmrec.ranking.wide import run_wide  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_rank_wide")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The wide table of one panel week (v2-s4-m0).")
    parser.add_argument("--part", required=True, help="wide-<week> (the job's part)")
    return parser.parse_args()


def run_job(part: str) -> int:
    """The week's wide table; return 0.

    Raises:
        ValueError: If the part is not wide-<week>.
    """
    kind, _, week = part.partition("-")
    if kind != "wide" or not week:
        raise ValueError(f"the part is wide-<week>, not {part}")
    run = start_ranking_job(get_paths(), os.environ, part, Path(__file__).name)
    require_machine(run, run.settings.machine, "cpu")
    LOGGER.info("run %s: %s; runtime %s", run.run_id, part, run.runtime.columns())
    run_wide(run, week)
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
