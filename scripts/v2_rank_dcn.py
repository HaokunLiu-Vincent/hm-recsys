"""CLI for v2-s4-m2: one part of phase A of DCNv2 (a v2 job on the T4 or the CPU).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine <machine> \
        --threads all --timeout-minutes <limit> --state states/s4m2-dcn \
        --milestone v2-s4-m2 --name s4m2-<part> --part <part> -- \
        python scripts/v2_rank_dcn.py --run <part>

A part is unit-gpu or ref-V1 ... ref-V4 (n1-standard-8 with a T4), or unit-cpu, lgb600 or gate
(c4-highcpu-16): configs/v2/ranking_dcnv2.yaml. The job runs the part only if the walk
(hmrec.ranking.dcn_plan) names it as runnable now; a part that stopped is resumed by its job
again: its committed targets are not computed again. Its side (torch for the DCNv2 parts,
LightGBM for lgb600, neither for gate) is imported inside the job only. Runs once per job
(hmrec.job_once), from committed code.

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
from hmrec.ranking.dcn_context import DcnRun, start_dcn_job  # noqa: E402
from hmrec.ranking.dcn_settings import GATE, LGB600  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_rank_dcn")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One part of phase A of DCNv2.")
    parser.add_argument("--run", required=True, help="the part's name (the job's part)")
    return parser.parse_args()


def run_part(run: DcnRun, name: str) -> None:
    """The part, with its side imported here."""
    if name == LGB600:
        from hmrec.ranking.lgb_rescore import run_lgb600

        run_lgb600(run)
    elif name == GATE:
        from hmrec.ranking.dcn_gate import run_gate

        run_gate(run)
    else:
        from hmrec.ranking.dcn_job import run_dcn_part

        run_dcn_part(run, name)


def run_job(name: str) -> int:
    """The part; return 0."""
    run = start_dcn_job(get_paths(), os.environ, name, Path(__file__).name)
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
