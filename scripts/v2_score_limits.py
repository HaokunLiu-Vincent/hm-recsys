"""CLI for v2-s6-m3, part D, on the laptop: the score sources' limits from their history.

    uv run python scripts/v2_score_limits.py losses --logs <folder>
    uv run python scripts/v2_score_limits.py write
    uv run python scripts/v2_score_limits.py show

`losses` copies R12's training losses of F1-T3 out of the log lines of its three chain jobs, the
only place that holds them, into the table configs/v2/score_sources.yaml names. The folder holds
each job's lines as <job id>.txt (bash infra/operate.sh v2-logs <job id>, read-only).

`write` computes the limits by the formula of configs/v2/score_sources.yaml (the user's decision 5
of 2026-12-22, fixed before any history was read) from the committed history tables, and writes
configs/v2/score_source_limits.yaml once. It needs a clean working tree: the limits come from
committed tables under committed definitions. Never replaces the file.

`show` prints the limits of the file.

Reads no label. Loads neither torch nor lightgbm.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.csv_records import append_rows
from hmrec.data.folds import load_fold_manifest
from hmrec.git_state import git_state
from hmrec.kept_weeks.history_context import PIPELINE_FIRST_WEEK
from hmrec.kept_weeks.history_settings import load_history_settings
from hmrec.kept_weeks.limits import HistoryTables, limit_lines, limits_from
from hmrec.kept_weeks.losses import LOG_COLUMNS, logged_losses
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import ProjectPaths, get_paths
from hmrec.recall_diagnosis.context import require_committed
from hmrec.run_records import RunStamp
from hmrec.tick_v2.score_limits import document, limits_path, read_limits, write_limits
from hmrec.tick_v2.score_sources import read_definitions

LOGGER = get_logger("scripts.v2_score_limits")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The score sources' limits.")
    commands = parser.add_subparsers(dest="command", required=True)
    losses = commands.add_parser("losses", help="copy R12's losses out of the jobs' log lines")
    losses.add_argument("--logs", type=Path, required=True, help="the folder with <job id>.txt")
    commands.add_parser("write", help="write configs/v2/score_source_limits.yaml once")
    commands.add_parser("show", help="print the limits of the file")
    return parser.parse_args()


def history_tables(paths: ProjectPaths) -> HistoryTables:
    """The history's tables in the repository."""
    definitions = read_definitions(paths)
    manifest = load_fold_manifest(paths.fold_manifest_file)
    settings = load_history_settings(definitions, manifest, PIPELINE_FIRST_WEEK)
    return HistoryTables(paths.project_root, settings)


def copy_losses(paths: ProjectPaths, logs: Path) -> None:
    """Write R12's logged losses into their table, once.

    Raises:
        FileExistsError: If the table exists.
    """
    tables = history_tables(paths)
    target = tables.loss("r12_log_table")
    if target.exists():
        raise FileExistsError(f"{target.name} exists: the losses are copied once")
    jobs = tables.settings.raw["losses"]["r12_chain_jobs"]
    append_rows(target, LOG_COLUMNS, logged_losses(paths.project_root, jobs, logs))
    LOGGER.info("wrote %s", target.relative_to(paths.project_root))


def write(paths: ProjectPaths) -> None:
    """Compute the limits and write their file, once, from committed files."""
    require_committed(RunStamp(*git_state(paths.project_root, paths.results_root)))
    tables, definitions = history_tables(paths), read_definitions(paths)
    limits = limits_from(tables, definitions)
    target = limits_path(paths, definitions)
    write_limits(target, document(limits, paths.project_root, tables.every()))
    LOGGER.info("wrote %s", target.relative_to(paths.project_root))
    show(paths)


def show(paths: ProjectPaths) -> None:
    """Print the committed limits, one line a signal."""
    for line in limit_lines(read_limits(paths, read_definitions(paths))):
        LOGGER.info("%s", line)


def main() -> int:
    """Run the command."""
    args = parse_args()
    setup_logging(logging.INFO)
    paths = get_paths()
    if args.command == "losses":
        copy_losses(paths, args.logs)
    elif args.command == "write":
        write(paths)
    else:
        show(paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
