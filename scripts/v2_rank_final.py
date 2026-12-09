"""CLI for v2-s4-m3: one part of the arms side by side and the lock (a v2 job on the CPU or T4).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine <machine> \
        --threads all --timeout-minutes <limit> --state states/s4m3-final \
        --milestone v2-s4-m3 --name s4m3-<part> --part <part> -- \
        python scripts/v2_rank_final.py --run <part>

A part is diag-f012, diag-f013, seed43, seed44, arms, lock-lgb or lock-blend (c4-highcpu-16), or
cid-*, catt-* or lock-dcn (n1-standard-8 with a T4): configs/v2/ranking_final.yaml. The job runs
the part only if the walk (hmrec.ranking.final_plan) names it as runnable now; a part that stopped
is resumed by its job again. Its side (LightGBM for the LightGBM parts and lock-lgb, torch for the
DCNv2 parts and lock-dcn, neither for arms and lock-blend) is imported inside the job only. Runs
once per job (hmrec.job_once), from committed code.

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
from hmrec.ranking.final_context import FinalRun, start_final_job  # noqa: E402
from hmrec.ranking.final_settings import ARMS, LOCK_BLEND, LOCK_DCN, LOCK_LGB  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_rank_final")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One part of v2-s4-m3.")
    parser.add_argument("--run", required=True, help="the part's name (the job's part)")
    return parser.parse_args()


def run_part(run: FinalRun, name: str) -> None:
    """The part, with its side imported here."""
    if name in (LOCK_LGB, *run.settings.parts_of("lightgbm")):
        from hmrec.ranking.final_lgb import run_lightgbm_part, run_lock_lgb

        if name == LOCK_LGB:
            run_lock_lgb(run)
        else:
            run_lightgbm_part(run, name)
    elif name in (LOCK_DCN, *run.settings.parts_of("dcnv2")):
        from hmrec.ranking.final_dcn import run_dcnv2_part, run_lock_dcn

        if name == LOCK_DCN:
            run_lock_dcn(run)
        else:
            run_dcnv2_part(run, name)
    elif name == ARMS:
        from hmrec.ranking.final_arms import run_arms

        run_arms(run)
    elif name == LOCK_BLEND:
        from hmrec.ranking.final_lock_blend import run_lock_blend

        run_lock_blend(run)
    else:
        raise ValueError(f"configs/v2/ranking_final.yaml names no part {name!r}")


def run_job(name: str) -> int:
    """The part; return 0."""
    run = start_final_job(get_paths(), os.environ, name, Path(__file__).name)
    LOGGER.info("run %s: part %s; runtime %s", run.m0.run_id, name, run.m0.runtime.columns())
    run_part(run, name)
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
