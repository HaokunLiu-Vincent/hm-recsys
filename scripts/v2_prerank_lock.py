"""CLI for v2-s3-m2, on the laptop: where m2 stands, and the lock of the pre-ranker.

    bash infra/operate.sh v2-download-records states/s3m1-search
    uv run python scripts/v2_prerank_lock.py status
    uv run python scripts/v2_prerank_lock.py write --decision "docs/decisions.md, <date>, <title>"

`status` reads the state's tables downloaded to artifacts/v2_cloud/states/s3m1-search/results/
(or --records), walks m2's plan (hmrec.preranking.panel_plan.resolve) with the lock if it
exists, and prints each step's decision, the depth rule's checks, the gates and the run that
can start now. It reads no label and writes nothing.

`write` writes configs/v2/prerank.lock.yaml once, from committed files only: the copies of the
state's tables in results/v2_s3_m1/ and results/v2_s3_m2/, and the copies of m2's records in
results/v2_s3_m2/target_records/ (hmrec.preranking.prerank_lock). It needs a clean working
tree: the lock names the commit of the tables it was written from. Never replaces the lock.

Loads neither torch nor lightgbm.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.config import load_selection_rule
from hmrec.git_state import git_state
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.preranking.panel_context import (
    committed_tables,
    load_panels,
    lock_context,
    locked_model,
    status_from,
)
from hmrec.preranking.panel_plan import PanelStatus
from hmrec.preranking.prerank_lock import lock_document, write_lock
from hmrec.preranking.search_context import load_settings
from hmrec.preranking.settings import load_prerank_settings
from hmrec.recall_diagnosis.context import require_committed
from hmrec.run_records import RunStamp

LOGGER = get_logger("scripts.v2_prerank_lock")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="v2-s3-m2: m2's status, or write the lock.")
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="where m2 stands (downloaded tables)")
    status.add_argument("--records", type=Path, default=None,
                        help="the downloaded results folder of the state")  # fmt: skip
    write = commands.add_parser("write", help="write configs/v2/prerank.lock.yaml once")
    write.add_argument("--decision", required=True, help="where the user's choice is written")
    return parser.parse_args()


def log_status(status: PanelStatus) -> None:
    """Log each step's decision, the depth rule's checks and the runnable run."""
    for note in status.notes:
        LOGGER.info("== %s", note)
    for check in status.depth_checks:
        LOGGER.info("   %s vs %s: %+.6f (margin %.6f), %d weeks better, %s", check.candidate,
                    check.reference, check.difference, check.margin, check.weeks_better,
                    "beats" if check.beats else "does not beat")  # fmt: skip
    if status.stopped:
        LOGGER.info("== STOPPED: %s", status.stopped)
    LOGGER.info("== the lock's model: %s", status.model)
    for run in status.runnable:
        LOGGER.info("== runnable now: %s (%s): %s", run.name, run.stage, run.config)


def show_status(records: Path | None) -> None:
    """Print where m2 stands from the downloaded tables."""
    project = get_paths()
    search = load_settings(project)
    folder = records or project.artifacts_root / "v2_cloud" / search.state / "results"
    gate_ratio = load_prerank_settings(project.preranking_config_file).measures.gate_ratio
    rule = load_selection_rule(project.selection_rule_file)
    status = status_from((load_panels(project, search), search, rule), [folder], gate_ratio,
                         locked_model(project))  # fmt: skip
    log_status(status)


def write(decision: str) -> None:
    """Write the lock once from the committed tables."""
    project = get_paths()
    commit, dirty = git_state(project.project_root, project.results_root)
    require_committed(RunStamp(commit, dirty))
    context = lock_context(project, decision, commit)
    sha256 = write_lock(project.prerank_lock_file,
                        lock_document(context, committed_tables(project)))  # fmt: skip
    LOGGER.info("wrote %s (sha256 %s)", project.prerank_lock_file, sha256)


def main() -> int:
    """Run the command; return 0."""
    args = parse_args()
    setup_logging(logging.INFO)
    if args.command == "status":
        show_status(args.records)
    else:
        write(args.decision)
    return 0


if __name__ == "__main__":
    sys.exit(main())
