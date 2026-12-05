"""CLI for v2-s2-m3, part B: write the lock of v2's recall once (on the laptop).

    uv run python scripts/v2_recall_lock.py --budget 1500 --union proposed \
        --chosen-on 2026-12-06 --decision "docs/decisions.md, 2026-12-06, <title>"

After the user chose the budget and the form of the union ("curve": the twelve channels at
the budget; "proposed": without the channels that failed their rule) from the tables of part
A's second run. Writes configs/v2/recall.lock.yaml from committed files only
(hmrec.frozen_candidates.lock_inputs): the union, its nested depths (every budget of the table
up to the chosen one) and the channels outside it. Never replaces the lock. Needs a clean
working tree: the lock names the commit of the tables it was written from.

Exit code 0: the lock was written (its sha256 is logged).
"""

import argparse
import logging
import sys

from hmrec.frozen_candidates.lock import write_lock
from hmrec.frozen_candidates.lock_inputs import Choice, lock_from_tables
from hmrec.git_state import git_state
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.recall_diagnosis.context import require_committed
from hmrec.run_records import RunStamp

LOGGER = get_logger("scripts.v2_recall_lock")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Write configs/v2/recall.lock.yaml once.")
    parser.add_argument("--budget", type=int, required=True, help="the user's budget")
    parser.add_argument("--union", required=True, choices=["curve", "proposed"])
    parser.add_argument("--chosen-on", required=True, help="the date of the user's choice")
    parser.add_argument("--decision", required=True, help="where the decision is written")
    return parser.parse_args()


def main() -> int:
    """Write the lock; return 0."""
    args = parse_args()
    setup_logging(logging.INFO)
    paths = get_paths()
    commit, dirty = git_state(paths.project_root, paths.results_root)
    require_committed(RunStamp(commit, dirty))
    choice = Choice(args.budget, args.union, args.chosen_on, args.decision)
    document = lock_from_tables(paths, choice, commit)
    sha256 = write_lock(paths.recall_lock_file, document)
    LOGGER.info("wrote %s (sha256 %s)", paths.recall_lock_file, sha256)
    return 0


if __name__ == "__main__":
    sys.exit(main())
