"""CLI for stage 6 (v2-s6-m2): roll back or withdraw a release of a pipeline state.

docs/mlops_v2.md §9.2, §9.3. Each use is a person's decision, run as one recorded job on the
pipeline state while no run of the state runs (v2-submit refuses a job beside a run):

    bash infra/operate.sh v2-submit ... --state states/<pipeline state> -- \
        python scripts/v2_release.py rollback --to previous|next|<release id>
    bash infra/operate.sh v2-submit ... --state states/<pipeline state> -- \
        python scripts/v2_release.py withdraw <release id> --reason "<why>"

The work runs once per job (hmrec.job_once). Exit code 0: done; a refused target or withdrawal
raises, and nothing is moved or written.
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
from hmrec.paths import PIPELINE_STATE_ROOT_VARIABLE, get_paths  # noqa: E402
from hmrec.tick_v2.job import run_release  # noqa: E402

LOGGER = get_logger("scripts.v2_release")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Roll back or withdraw a release (v2-s6-m2).")
    commands = parser.add_subparsers(dest="command", required=True)
    back = commands.add_parser("rollback", help="move the pointer to another release")
    back.add_argument("--to", required=True, help="previous, next, or a release id")
    away = commands.add_parser("withdraw", help="withdraw a release")
    away.add_argument("release", help="the release id, <yyyy-mm-dd>-a<n>")
    away.add_argument("--reason", required=True, help="why the release is withdrawn")
    return parser.parse_args()


def main() -> int:
    """Run the command once per job."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    state_root = Path(os.environ[PIPELINE_STATE_ROOT_VARIABLE])
    target = args.to if args.command == "rollback" else args.release
    reason = "" if args.command == "rollback" else args.reason
    return run_once(
        state_root / "jobs",
        os.environ,
        Path(__file__).name,
        lambda: run_release(project, os.environ, args.command, (target, reason)),
    )


if __name__ == "__main__":
    sys.exit(main())
